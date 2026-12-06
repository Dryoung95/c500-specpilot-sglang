import json
import re
import statistics
import sys
from pathlib import Path

fields = ("draft", "verify", "accept", "commit")
pattern = re.compile(
    r"C500_VERIFY prefix=\[(\d+)\] "
    + " ".join(rf"{field}_ms=([\d.]+)" for field in fields)
)
timings = {512: [], 4096: []}
for line in Path(sys.argv[1]).read_text().splitlines():
    match = pattern.search(line)
    if not match:
        continue
    prefix = int(match[1])
    for length in timings:
        if length <= prefix < length + 256:
            timings[length].append(tuple(float(match[i]) for i in range(2, 6)))
for length, rows in timings.items():
    if not rows:
        continue
    medians = {
        f"{field}_median_ms": statistics.median(row[i] for row in rows)
        for i, field in enumerate(fields)
    }
    verify_share = sum(row[1] for row in rows) / sum(sum(row) for row in rows)
    print(json.dumps(dict(input_length=length, traced_rounds=len(rows),
                          verify_share_of_instrumented_stages=verify_share, **medians)))
