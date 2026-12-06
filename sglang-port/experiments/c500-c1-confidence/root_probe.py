"""Rebuild the shared prefix before a divergent target verify root."""

import ast
import json
import re
import sys
from pathlib import Path

import requests

from prefix_trace import load_rows, request


VERIFY = re.compile(
    r"C500_VERIFY prefix=\[(\d+)\].*? tokens=(.*?) top_ids=(.*?) top_logits=(\[.*?\])(?: rid=|$)"
)


def main(out):
    root = Path(__file__).resolve().parent
    frozen = root.parent / "c500-c1-iteration-04/norm-native-reduction/results.jsonl"
    tasks = {row["id"]: row for row in load_rows(frozen)}
    controls = {
        (row["id"], row["offset"]): row["output_ids"]
        for row in load_rows(root / "screen-1/screen.jsonl")
    }
    differences = json.loads((root / "prefix-differences.json").read_text())
    cases = [
        row for row in differences
        if row["boost"] == "0.8" and row["control"]["depth"] == row["candidate"]["depth"] == 0
    ]
    with requests.Session() as session, (out / "root-probe.jsonl").open("x") as handle:
        for i, case in enumerate(cases):
            task = case["id"]
            offset = case["prefix_output_tokens"]
            position = case["position"]
            task_row = tasks[task]
            continuation = controls[task, offset]
            prompt = task_row["input_ids"] + task_row["output_ids"][:offset]
            prompt += continuation[:position - 2]
            rid = f"root-{i}"
            ids = request(session, rid, prompt, 2)
            row = {
                "rid": rid,
                "id": task,
                "offset": offset,
                "position": position,
                "input_len": len(prompt),
                "original_root": continuation[position - 2],
                "original_predictions": [case["control_token"], case["candidate_token"]],
                "output_ids": ids,
            }
            print(json.dumps(row), file=handle, flush=True)
            print(rid, task, offset, position, ids, flush=True)


def verify_roots(folder):
    steps = {}
    with (folder / "server.log").open() as handle:
        for line in handle:
            match = VERIFY.search(line)
            if match is None:
                continue
            prefix, tokens, top_ids, top_logits = match.groups()
            tokens = ast.literal_eval(tokens)[0]
            logits = dict(zip(ast.literal_eval(top_ids)[0], ast.literal_eval(top_logits)[0]))
            steps.setdefault((int(prefix), tokens[0]), []).append((tokens, logits))
    result = {}
    for row in load_rows(folder / "root-probe.jsonl"):
        root, prediction = row["output_ids"]
        tokens, logits = steps[row["input_len"], root][0]
        assert logits[prediction] == max(logits.values()), row
        result[row["rid"]] = dict(row, tree=tokens, top_logits=logits)
    return result


def compare(control, candidate):
    baseline = verify_roots(control)
    comparison = verify_roots(candidate)
    assert baseline.keys() == comparison.keys()
    results = []
    for rid, a in baseline.items():
        b = comparison[rid]
        assert (a["id"], a["offset"], a["position"]) == (b["id"], b["offset"], b["position"])
        results.append({
            "id": a["id"],
            "offset": a["offset"],
            "position": a["position"],
            "original_root": a["original_root"],
            "original_predictions": a["original_predictions"],
            "prefilled_roots": [a["output_ids"][0], b["output_ids"][0]],
            "fresh_predictions": [a["output_ids"][1], b["output_ids"][1]],
            "fresh_top_logits": [a["top_logits"], b["top_logits"]],
            "same_tree_tokens": a["tree"] == b["tree"],
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main(Path(sys.argv[1]))
