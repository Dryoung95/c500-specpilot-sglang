"""Compare fixed-output screens against their matching GDN verifier controls."""

import json
import sys
from pathlib import Path


def summarize(root, tags):
    def load(tag):
        with (root / tag / "screen.jsonl").open() as handle:
            rows = {(r["id"], r["offset"]): r for r in map(json.loads, handle)}
        assert len(rows) == 18
        return rows

    control = load(tags[0])
    results = []
    for tag in tags:
        rows = load(tag)
        assert rows.keys() == control.keys()
        changes = []
        for case, ref in control.items():
            a, b = ref["output_ids"], rows[case]["output_ids"]
            assert len(a) == len(b) == 128
            if a != b:
                i = next(i for i, (x, y) in enumerate(zip(a, b), 1) if x != y)
                changes.append({"id": case[0], "offset": case[1], "position": i,
                                "control": a[i - 1], "candidate": b[i - 1]})
        results.append({
            "run": tag,
            "rounds": sum(row["rounds"] for row in rows.values()),
            "seconds": sum(row["elapsed_s"] for row in rows.values()),
            "match": len(rows) - len(changes),
            "differences": changes,
        })
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).resolve().parent, sys.argv[1:]), indent=2))
