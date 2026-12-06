"""Locate the verifying row that emitted each first differing token."""

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

from prefix_trace import load_rows


TRACE = re.compile(
    r"C500_VERIFY prefix=(\[\d+\]) draft_ms=.*? path=(.*?) tokens=(.*?) "
    r"top_ids=(.*?) top_logits=(.*?) rid=(\S+) parents=(.*?) predicted=(.*)$"
)
ROOT = Path(__file__).resolve().parent


def load_verify_steps(folder):
    path = folder / "server.log"
    traces = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            record = TRACE.search(line)
            if not record:
                continue
            prefix, path, tokens, top_ids, top_logits, rid, parents, predicted = record.groups()
            traces[rid].append({
                "prefix": ast.literal_eval(prefix)[0],
                "path": ast.literal_eval(path)[0],
                "tokens": ast.literal_eval(tokens)[0],
                "parents": ast.literal_eval(parents)[0],
                "predicted": ast.literal_eval(predicted)[0],
                "top_ids": ast.literal_eval(top_ids),
                "top_logits": ast.literal_eval(top_logits),
            })
    return traces


def load_trace(folder):
    traces = load_verify_steps(folder)
    rows = load_rows(folder / "prefix-trace.jsonl")
    return {
        (row["id"], row["offset"]): (row, traces[row["rid"]])
        for row in rows
    }


def check_acceptance(step, path):
    current = 0
    expected_path = [current]
    for _ in path[1:]:
        current = next(
            idx
            for idx, parent in enumerate(step["parents"])
            if parent == current and step["tokens"][idx] == step["predicted"][current]
        )
        expected_path.append(current)
    assert expected_path == path
    assert not any(
        parent == current and step["tokens"][idx] == step["predicted"][current]
        for idx, parent in enumerate(step["parents"])
    )


def find_row(row, traces, position):
    requested_parent = row["input_len"] + position - 2
    for step in traces:
        depth = requested_parent - step["prefix"]
        path = [node for node in step["path"] if node >= 0]
        if not 0 <= depth < len(path):
            continue
        check_acceptance(step, path)
        node = path[depth]
        predicted = step["predicted"][node]
        assert predicted == row["output_ids"][position - 1], (row["rid"], position, predicted)
        logits = dict(zip(step["top_ids"][node], step["top_logits"][node]))
        assert logits[predicted] == max(logits.values())
        return {
            "prefix_len": step["prefix"],
            "depth": depth,
            "row": node,
            "local_prefix_ids": [step["tokens"][i] for i in path[:depth + 1]],
            "predicted": predicted,
            "top_logits": logits,
            "forced_prefill": row["forced"][str(position)],
        }
    raise ValueError(f"No verify row for {row['rid']} at output position {position}")


def main():
    results = []
    control = load_trace(ROOT / "trace-0")
    control_screen = {
        (row["id"], row["offset"]): row["output_ids"]
        for row in load_rows(ROOT / "screen-1/screen.jsonl")
    }
    for key, ids in control_screen.items():
        assert control[key][0]["output_ids"] == ids, key

    for arm in json.loads((ROOT / "screen-summary.json").read_text())[1:]:
        boost = arm["temperature"]
        candidate = load_trace(ROOT / f"trace-{boost}")
        differences = {
            (row["id"], row["prefix_output_tokens"]): row
            for row in arm["divergences"]
        }
        candidate_screen = {
            (row["id"], row["offset"]): row["output_ids"]
            for row in load_rows(ROOT / f"screen-{boost}/screen.jsonl")
        }
        for key, ids in candidate_screen.items():
            assert candidate[key][0]["output_ids"] == ids, (boost, key)
        for key, difference in differences.items():
            control_row, control_trace = control[key]
            candidate_row, candidate_trace = candidate[key]
            position = difference["position"]
            assert control_row["output_ids"][:position - 1] == candidate_row["output_ids"][:position - 1]
            a = find_row(control_row, control_trace, position)
            b = find_row(candidate_row, candidate_trace, position)
            assert a["predicted"] == difference["control_token"]
            assert b["predicted"] == difference["candidate_token"]
            results.append(dict(boost=boost, **difference, control=a, candidate=b))
    (ROOT / "prefix-differences.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in sorted(results, key=lambda row: row["position"]):
        a, b = result["control"], result["candidate"]
        ids = (a["predicted"], b["predicted"])
        print(
            result["boost"], result["id"], result["prefix_output_tokens"], result["position"],
            ids, [a["top_logits"].get(i) for i in ids], [b["top_logits"].get(i) for i in ids],
            (a["forced_prefill"], b["forced_prefill"]),
        )


if __name__ == "__main__":
    main()
