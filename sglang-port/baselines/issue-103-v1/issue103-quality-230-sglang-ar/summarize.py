import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
items = json.loads((root / "manifest.json").read_text())
pilot = json.loads((root.parent / "issue103-quality-23/manifest.json").read_text())
by_id = {item["id"]: item for item in items}
assert len(by_id) == len(items) == 230
assert all(by_id[item["id"]] == item for item in pilot)
results = root / "results.jsonl"
rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
assert [row["id"] for row in rows] == list(by_id)[:len(rows)]
counts = Counter(item["id"].split("/")[0] for item in items)
summary = {}
for suite, total in counts.items():
    subset = [r for r in rows if r["id"].split("/")[0] == suite]
    assert all(len(r["output_ids"]) == r["meta_info"]["completion_tokens"] for r in subset)
    summary[suite] = dict(total=total, generated=len(subset),
                          scored=sum(r["correct"] is not None for r in subset),
                          correct=sum(r["correct"] is True for r in subset),
                          truncated=sum(r["meta_info"]["finish_reason"]["type"] == "length" for r in subset),
                          elapsed_s=sum(r["elapsed_s"] for r in subset))
print(json.dumps(summary, indent=2))
