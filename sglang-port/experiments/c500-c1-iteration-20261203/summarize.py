import argparse
import json
import statistics
from pathlib import Path


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def quality(path, ids):
    rows = {row["id"]: row for row in read_jsonl(path / "results.jsonl")}
    code_scores = {
        row["id"]: row["correct"]
        for row in json.loads((path / "humaneval-scores.json").read_text())
    }
    subset = [rows[key] for key in ids]
    passed = {row["id"] for row in subset if code_scores.get(row["id"], row["correct"])}
    times = sum(row["elapsed_s"] for row in subset)
    tokens = sum(len(row["output_ids"]) for row in subset)
    verifies = sum(row["meta_info"].get("spec_verify_ct", 0) for row in subset)
    accepted = sum(row["meta_info"].get("spec_num_correct_drafts", 0) for row in subset)
    per_set = {}
    for name, prefix in (("MMLU", "mmlu/"), ("GSM8K", "gsm8k/"), ("HumanEval", "HumanEval/")):
        keys = {key for key in ids if key.startswith(prefix)}
        per_set[name] = [len(passed & keys), len(keys)]
    return {
        "requests": len(subset),
        "seconds": times,
        "passed": len(passed),
        "by_dataset": per_set,
        "failed": sorted(set(ids) - passed),
        "tokens": tokens,
        "tok_s": tokens / times,
        "verification_rounds": verifies,
        "accepted_per_verify": accepted / verifies if verifies else None,
        "length_finishes": [r["id"] for r in subset if r["meta_info"]["finish_reason"]["type"] == "length"],
    }, {row["id"]: row for row in subset}


def first_differences(reference, candidate):
    differing = {}
    for key, left in reference.items():
        right = candidate[key]
        if left == right:
            continue
        limit = min(len(left), len(right))
        i = next((i for i in range(limit) if left[i] != right[i]), limit)
        differing[key] = {
            "first_difference_1_based": i + 1,
            "reference_token": left[i] if i < len(left) else None,
            "candidate_token": right[i] if i < len(right) else None,
            "reference_tokens": len(left),
            "candidate_tokens": len(right),
        }
    return {"matches": len(reference) - len(differing), "requests": len(reference), "different": differing}


def fixed(path):
    details = read_jsonl(path / "fixed.jsonl")
    repetitions = read_jsonl(path / "fixed.log")
    output = {}
    for length in sorted({row["input"] for row in details}):
        rows = [row for row in details if row["input"] == length]
        rounds = [row for row in repetitions if row["input"] == length]
        assert sum(row["input"] == length for row in details) == len({row["index"] for row in rows}) * len(rounds), path
        verifies = sum(row["verification_rounds"] or 0 for row in rows)
        accepted = sum(row["accepted_draft_tokens"] or 0 for row in rows)
        output[length] = {
            "requests": len(rows),
            "repetitions": len(rounds),
            "median_round_wall_tok_s": statistics.median(row["tok_s"] for row in rounds),
            "median_round_ttft_p50_s": statistics.median(row["ttft_p50_s"] for row in rounds),
            "median_round_tpot_p50_ms": statistics.median(row["tpot_p50_ms"] for row in rounds),
            "accepted_per_verify": accepted / verifies if verifies else None,
        }
    return output, {
        f'{r["input"]}/{r["index"]}/{r["round"]}': r["output_ids"]
        for r in details
    }


def fixed_ar(path, candidate_path):
    paired = read_jsonl(candidate_path / "fixed.jsonl")
    result = {}
    for length in sorted({row["input"] for row in paired}):
        metrics = []
        for rep in sorted({r["round"] for r in paired if r["input"] == length}):
            indices = {row["index"] for row in paired if row["round"] == rep and row["input"] == length}
            rows = [r for r in read_jsonl(path / f"{length}-r{rep}.jsonl") if r["index"] in indices]
            assert {r["index"] for r in rows} == indices
            metrics.append({
                "tok_s": sum(r["tokens"] for r in rows) / sum(r["elapsed_s"] for r in rows),
                "ttft_s": statistics.median(r["ttft_s"] for r in rows),
                "tpot_ms": statistics.median(r["tpot_ms"] for r in rows),
            })
        result[length] = {
            "paired_frozen_ar_sum_request_tok_s": statistics.median(r["tok_s"] for r in metrics),
            "paired_frozen_ar_ttft_p50_s": statistics.median(r["ttft_s"] for r in metrics),
            "paired_frozen_ar_tpot_p50_ms": statistics.median(r["tpot_ms"] for r in metrics),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = args.root.parent
    control = data / "issue103-quality-50-tree-wy"
    ids = [r["id"] for r in json.loads((control / "manifest.json").read_text())]
    sources = {
        "ar-frozen": data / "issue103-quality-230-sglang-ar",
        "stock-frozen": data / "issue103-quality-50-stock-c1",
        "tree-32-frozen": control,
    }
    sources.update({
        dir.name: dir for dir in sorted(args.root.iterdir())
        if (dir / "server.log").exists()
        and ((dir / "humaneval-scores.json").exists() or (dir / "fixed.log").exists())
    })
    report = {}
    quality_ref = {}
    fixed_ref = {}
    for name, path in sources.items():
        entry = {}
        if (path / "humaneval-scores.json").exists():
            result, records = quality(path, ids)
            quality_ref[name] = {key: row["output_ids"] for key, row in records.items()}
            entry["quality"] = result
        if (path / "fixed.log").exists():
            result, fixed_ref[name] = fixed(path)
            entry["fixed"] = result
        report[name] = entry
    for name, entry in report.items():
        if name in quality_ref and name != "tree-32-frozen":
            entry["quality_vs_tree_32_frozen"] = first_differences(quality_ref["tree-32-frozen"], quality_ref[name])
            dropped = set(entry["quality"]["failed"]) - set(report["tree-32-frozen"]["quality"]["failed"])
            gained = set(report["tree-32-frozen"]["quality"]["failed"]) - set(entry["quality"]["failed"])
            entry["lost_tree_32_passes"] = sorted(dropped)
            entry["gained_tree_32_passes"] = sorted(gained)
            seconds = entry["quality"]["seconds"]
            entry["quality_speedup_vs_ar"] = report["ar-frozen"]["quality"]["seconds"] / seconds
            entry["quality_speedup_vs_stock"] = report["stock-frozen"]["quality"]["seconds"] / seconds
        if name in quality_ref and name != "ar-frozen":
            entry["quality_token_differences_vs_ar"] = first_differences(quality_ref["ar-frozen"], quality_ref[name])
        if name in fixed_ref and "tree-32" in fixed_ref and name != "tree-32":
            reference = fixed_ref["tree-32"]
            candidate = fixed_ref[name]
            if set(reference) == set(candidate):
                entry["fixed_vs_tree_32"] = first_differences(reference, candidate)
        if name in fixed_ref:
            paired = fixed_ar(data / "issue103-stream-c1", sources[name])
            for length, values in paired.items():
                entry["fixed"][length].update(values)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name, value in report.items():
        info = value.get("quality")
        if info:
            print(name, f'{info["seconds"]:.2f}s, {info["passed"]}/{info["requests"]}, {info["tokens"]} tokens')
        if "fixed" in value:
            print(name, {i: round(row["median_round_tpot_p50_ms"], 3) for i, row in value["fixed"].items()})
        if "lost_tree_32_passes" in value:
            print("  dropped", value["lost_tree_32_passes"], "gained", value["gained_tree_32_passes"])
    print(args.output)


if __name__ == "__main__":
    main()
