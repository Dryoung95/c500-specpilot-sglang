"""Compare full generated token sequences using the frozen 20-request AR run."""

import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

BASELINE = Path("/data/specpilot-data/work/bench/c500-ar-graph-20.json")


def read_result(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    digest, reference = Path(__file__).with_name("sglang-ar-reference.sha256").read_text().split()
    baseline_bytes = BASELINE.read_bytes()
    if Path(reference) != BASELINE or hashlib.sha256(baseline_bytes).hexdigest() != digest:
        parser.error("the frozen AR result failed its SHA-256 check")
    baseline = json.loads(baseline_bytes)
    candidate = read_result(args.candidate)
    for field in ("inputs", "sampling", "concurrency"):
        if baseline[field] != candidate.get(field):
            parser.error(f"candidate differs from the baseline in {field}")

    inputs = baseline["inputs"]
    expected = baseline["outputs"]
    actual = candidate["outputs"]
    if len(inputs) != 20 or inputs.keys() != expected.keys() or expected.keys() != actual.keys():
        parser.error("expected exactly the same 20 output records as the reference")

    matched = 0
    for key, expected_ids in expected.items():
        actual_ids = actual[key]
        if not expected_ids or not actual_ids:
            parser.error(f"missing generated token IDs for {key}")
        if expected_ids == actual_ids:
            matched += 1
            continue

        for position, (reference, generated) in enumerate(zip_longest(expected_ids, actual_ids), 1):
            if reference != generated:
                print(f"{key}: token {position}, AR={reference}, candidate={generated}, "
                      f"lengths={len(expected_ids)}/{len(actual_ids)}")
                break

    print(f"Full output token equality: {matched}/{len(inputs)}")
    passes = candidate.get("repeats_rows", [])
    if candidate.get("repeats") != len(passes) or not passes:
        parser.error("candidate timing pass records are incomplete")
    failed = matched != len(inputs)
    for index, rows in enumerate(passes, 1):
        if len(rows) != len(inputs) or {row["id"] for row in rows} != inputs.keys():
            parser.error(f"candidate timing pass {index} has a different request set")
        pass_matches = 0
        for row in rows:
            key = row["id"]
            expected_digest = hashlib.sha256(
                json.dumps(expected[key], separators=(",", ":")).encode()
            ).hexdigest()
            sequence_matches = True
            if "output_ids" in row:
                generated = row["output_ids"]
                if not isinstance(generated, list) or not generated:
                    parser.error(f"{key}: missing token IDs on timing pass {index}")
                for position, (reference, token) in enumerate(zip_longest(expected[key], generated), 1):
                    if reference != token:
                        print(f"{key}: timing pass {index}, token {position}, AR={reference}, candidate={token}")
                        sequence_matches = False
                        break
            if row["output_sha256"] != expected_digest:
                if index > 1 or expected[key] == actual[key]:
                    print(f"{key}: output checksum differs on timing pass {index}")
                sequence_matches = False
            pass_matches += sequence_matches
        print(f"Timing pass {index} full output equality: {pass_matches}/{len(inputs)}")
        failed |= pass_matches != len(inputs)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
