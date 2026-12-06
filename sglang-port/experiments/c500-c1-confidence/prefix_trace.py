"""Replay divergent requests and prefill their common prefixes."""

import gzip
import json
import os
import random
import sys
from pathlib import Path

import requests


def load_rows(path):
    if path.is_file():
        with path.open() as handle:
            return list(map(json.loads, handle))
    with gzip.open(path.with_suffix(path.suffix + ".gz"), "rt") as handle:
        return list(map(json.loads, handle))


def request(session, rid, prompt, length):
    response = session.post(
        "http://127.0.0.1:30103/generate",
        json={
            "rid": rid,
            "input_ids": prompt,
            "sampling_params": {
                "temperature": 0,
                "top_k": 1,
                "max_new_tokens": length,
                "ignore_eos": True,
            },
        },
        timeout=180,
    )
    response.raise_for_status()
    result = response.json()
    ids = result["output_ids"]
    assert len(ids) == length, (rid, len(ids), length)
    return ids


def main(out):
    root = Path(__file__).resolve().parent
    results_dir = root.parent / "c500-c1-iteration-04/norm-native-reduction"
    tasks = {row["id"]: row for row in load_rows(results_dir / "results.jsonl")}
    controls = {
        (row["id"], row["offset"]): row["output_ids"]
        for row in load_rows(root / "screen-1/screen.jsonl")
    }
    cases = {key: set() for key in controls}
    held_out = set()
    if os.environ.get("SPECPILOT_C500_LATTICE_AUDIT"):
        rng = random.Random(50108)
        screened = {task for task, _ in cases}
        for benchmark in ("mmlu", "gsm8k", "HumanEval"):
            ids = sorted(
                task
                for task, row in tasks.items()
                if task.startswith(f"{benchmark}/")
                and task not in screened
                and len(row["output_ids"]) >= 128
            )
            for task in rng.sample(ids, 3):
                held_out.update({(task, 0), (task, 128)})
        cases.update((key, set()) for key in held_out)
    for arm in json.loads((root / "screen-summary.json").read_text())[1:]:
        for row in arm["divergences"]:
            key = (row["id"], row["prefix_output_tokens"])
            cases.setdefault(key, set()).add(row["position"])

    with requests.Session() as session, (out / "prefix-trace.jsonl").open("x") as handle:
        rng = random.Random(10102)
        request(session, "warmup", [rng.randrange(1000, 20000) for _ in range(512)], 128)
        for i, (key, positions) in enumerate(sorted(cases.items())):
            task, offset = key
            prompt = tasks[task]["input_ids"] + tasks[task]["output_ids"][:offset]
            continuation = controls.get(key)
            rid = f"free-{i}"
            free = request(session, rid, prompt, 128)
            forced = {}
            for position in sorted(positions):
                teacher_prompt = prompt + continuation[: position - 1]
                forced[position] = request(session, f"forced-{i}-{position}", teacher_prompt, 1)[0]
            row = {
                "id": task,
                "offset": offset,
                "rid": rid,
                "held_out": key in held_out,
                "input_len": len(prompt),
                "output_ids": free,
                "forced": forced,
            }
            print(json.dumps(row), file=handle, flush=True)
            print(rid, task, offset, forced, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
