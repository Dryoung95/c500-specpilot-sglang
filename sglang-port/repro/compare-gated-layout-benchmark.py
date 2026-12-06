"""Compare two fixed-workload candidates against the captured SGLang AR run."""

import argparse
import hashlib
import json
import math
from itertools import zip_longest
from pathlib import Path
from statistics import geometric_mean

BASELINE = Path("/data/specpilot-data/work/bench/c500-ar-graph-20.json")


def first_mismatch(reference, generated):
    for position, (expected, actual) in enumerate(zip_longest(reference, generated), 1):
        if expected != actual:
            return position
    return None


def compare(ar, candidate):
    for field in ("inputs", "sampling", "concurrency"):
        if candidate[field] != ar[field]:
            raise ValueError(f"Different {field} in {candidate['tag']}")
    reference = ar["outputs"]
    outputs = candidate["outputs"]
    rates = {row["id"]: row["tok_s"] for row in candidate["per_request"]}
    ar_rates = {row["id"]: row["tok_s"] for row in ar["per_request"]}
    if (len(reference) != 20 or len(candidate["per_request"]) != 20
            or reference.keys() != outputs.keys() or reference.keys() != rates.keys()
            or reference.keys() != ar_rates.keys()
            or not all(reference.values()) or not all(outputs.values())):
        raise ValueError(f"Incomplete fixed workload in {candidate['tag']}")
    ratios = [rates[key] / ar_rates[key] for key in reference]
    if not all(math.isfinite(rate) and rate > 0 for rate in ratios):
        raise ValueError("Throughput ratios must be finite and positive")
    mismatch = {key: first_mismatch(reference[key], outputs[key]) for key in reference}
    rows = candidate["per_request"]
    rounds = sum(row["spec_verify_ct"] for row in rows)
    tokens = sum(row["completion_tokens"] for row in rows)
    return {
        "verification_rounds": rounds,
        "tokens_per_verify": tokens / rounds if rounds else None,
        "e2e_geomean_ms_per_verify": (
            geometric_mean(1000 * row["latency_s"] / row["spec_verify_ct"] for row in rows)
            if all(row["spec_verify_ct"] > 0 for row in rows) else None
        ),
        "tag": candidate["tag"],
        "exact_matches": sum(pos is None for pos in mismatch.values()),
        "requests": len(reference),
        "geomean_vs_ar": geometric_mean(ratios),
        "wall_tok_s": candidate["pass_wall_tok_s"],
        "peak_gpu_mem_gib": candidate["peak_gpu_mem_gib"],
        "first_mismatch": mismatch,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    expected_digest, reference_path = Path(__file__).with_name(
        "sglang-ar-reference.sha256"
    ).read_text().split()
    baseline = BASELINE.read_bytes()
    if Path(reference_path) != BASELINE or hashlib.sha256(baseline).hexdigest() != expected_digest:
        parser.error("the frozen SGLang AR result failed its SHA-256 check")
    ar = json.loads(baseline)
    previous, candidate = (json.loads(path.read_text()) for path in (args.before, args.after))
    before, after = (compare(ar, variant) for variant in (previous, candidate))
    changed = {
        key: [pos, after["first_mismatch"][key]]
        for key, pos in before["first_mismatch"].items()
        if pos != after["first_mismatch"][key]
    }
    print(json.dumps({"before": before, "after": after, "changed": changed}, indent=2))


if __name__ == "__main__":
    main()
