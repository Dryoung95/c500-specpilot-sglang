"""Rank equal-work screens and record first output divergences."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent


def load(temp):
    with (root / f"screen-{temp}/screen.jsonl").open() as handle:
        return {(r["id"], r["offset"]): r for r in map(json.loads, handle)}


control = load("1")
assert len(control) == 18
results = []
for temp in ("1", *sys.argv[1:]):
    rows = load(temp)
    assert rows.keys() == control.keys(), temp
    divergence = []
    matched = []
    for key, row in rows.items():
        left, right = control[key]["output_ids"], row["output_ids"]
        i = next((i for i,(a,b) in enumerate(zip(left,right),1) if a != b), None)
        if i is not None:
            divergence.append(dict(id=key[0], prefix_output_tokens=key[1], position=i,
                                   control_token=left[i-1], candidate_token=right[i-1]))
        else:
            matched.append(key)
    results.append(dict(temperature=temp, requests=len(rows), output_tokens=sum(len(x["output_ids"]) for x in rows.values()),
                        seconds=sum(x["elapsed_s"] for x in rows.values()),
                        rounds=sum(x["rounds"] for x in rows.values()),
                        accepted=sum(x["accepted"] for x in rows.values()),
                        matched_prefix_rounds={
                            "control": sum(control[key]["rounds"] for key in matched),
                            "candidate": sum(rows[key]["rounds"] for key in matched),
                        }, divergences=divergence))
(root/"screen-summary.json").write_text(json.dumps(results, indent=2)+"\n")
for row in results:
    print(row["temperature"], row["rounds"], round(row["seconds"],2), len(row["divergences"]))
