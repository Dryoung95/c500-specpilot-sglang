import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent.parent
audit = root / "c500-c1-iteration-07/audit"
requests = defaultdict(list)
for line in (audit / "draft-audit.jsonl").read_text().splitlines():
    row = json.loads(line)
    requests[row["rid"]].append(row)
screen = [json.loads(line) for line in (audit / "screen.jsonl").read_text().splitlines()]
ranks = defaultdict(Counter)
for rows, sample in zip(list(requests.values())[-len(screen):], screen, strict=True):
    assert all(row["input_len"] == rows[0]["input_len"] for row in rows)
    for row in rows:
        depth = row["accepted"]
        if depth > 2 or row["prefix"] + depth + 1 >= row["input_len"] + len(sample["output_ids"]):
            continue
        tokens = row["lattice"][depth]
        rank = tokens.index(row["bonus"]) + 1 if row["bonus"] in tokens else "missing"
        ranks[depth + 1][rank] += 1
print(json.dumps(ranks, indent=2))
