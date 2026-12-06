from collections import Counter, defaultdict
import json
from pathlib import Path

root = Path(__file__).resolve().parent
def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

timed = load(root.parent / "c500-c1-iteration-06/screen-1/screen.jsonl")
instrumented = load(root / "audit/screen.jsonl")
assert [(x["id"],x["offset"]) for x in timed] == [(x["id"],x["offset"]) for x in instrumented]
raw = load(root / "audit/draft-audit.jsonl")
by_request = defaultdict(list)
for row in raw:
    by_request[row["rid"]].append(row)
# 122-token server warmup and a 512-token client warmup precede the evaluation requests.
requests = list(by_request.values())[-len(instrumented):]
counts = Counter()
coverage = Counter()
by_depth = defaultdict(Counter)
for rows, sample in zip(requests, instrumented, strict=True):
    eligible = [row for row in rows if row["prefix"] + row["accepted"] + 1 < row["input_len"] + len(sample["output_ids"])]
    for row in eligible:
        depth = row["accepted"]
        at_depth = row["lattice"][depth] if depth < len(row["lattice"]) else []
        case = "available_not_selected" if row["bonus"] in at_depth else "missing_at_depth"
        counts[case] += 1
        by_depth[depth][case] += 1
        if depth <= 2:
            coverage[case] += 1
result = dict(screen_identity=sum(x["output_ids"]==y["output_ids"] for x,y in zip(timed,instrumented)),
              requests=len(instrumented), rounds_by_acceptance_stop=counts, low_acceptance=coverage,
              acceptance_stops_by_depth=by_depth,
              observed_extra_rounds_excluded=sum(map(len,requests))-counts.total())
print(json.dumps(result,indent=2))
(root / "audit-summary.json").write_text(json.dumps(result,indent=2)+"\n")
