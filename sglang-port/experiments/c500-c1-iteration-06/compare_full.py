import argparse
import importlib.util
import json
from pathlib import Path

PREVIOUS = Path("/data/specpilot-data/c500-c1-iteration-20261203")
spec = importlib.util.spec_from_file_location("c1_summary", PREVIOUS / "summarize.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def collect(path, ids):
    result = {}
    tokens = {}
    if (path / "humaneval-scores.json").exists():
        q, rows = summary.quality(path, ids)
        result["quality"] = q
        tokens["quality"] = {key: row["output_ids"] for key, row in rows.items()}
    if (path / "device-end.log").exists() and (path / "fixed.log").exists():
        result["fixed"], tokens["fixed"] = summary.fixed(path)
    return result, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    control = PREVIOUS.parent / "c500-c1-iteration-04" / "norm-native-reduction"
    manifest = (control / "manifest.json").read_bytes()
    ids = [row["id"] for row in json.loads(manifest)]
    base, baseline_tokens = collect(control, ids)
    ar_seconds = json.loads((PREVIOUS / "summary.json").read_text())["ar-frozen"]["quality"]["seconds"]
    report = {"baseline": base}
    for run in args.runs:
        result, tokens = collect(run, ids)
        if "quality" in result:
            assert (run / "manifest.json").read_bytes() == manifest
            q = result["quality"]
            result["vs_prior_passed"] = {
                "lost": sorted(set(q["failed"]) - set(base["quality"]["failed"])),
                "gained": sorted(set(base["quality"]["failed"]) - set(q["failed"])),
            }
            result["quality_speedup_vs_pure_ar"] = ar_seconds / q["seconds"]
            print(f'{run.name} {q["seconds"]:.2f}s {q["passed"]}/50 {q["tokens"]} tokens {result["quality_speedup_vs_pure_ar"]:.3f}x AR')
            print("  ", result["vs_prior_passed"])
        for metric in tokens:
            result[metric + "_token_comparison"] = comparison = summary.first_differences(
                baseline_tokens[metric], tokens[metric]
            )
            print(f'   {metric} token match {comparison["matches"]}/{comparison["requests"]}')
        for length, f in result.get("fixed", {}).items():
            print(f'   {length} / 256  {f["median_round_wall_tok_s"]:.2f} tok/s, {f["median_round_tpot_p50_ms"]:.2f} ms TPOT')
        report[run.name] = result
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
