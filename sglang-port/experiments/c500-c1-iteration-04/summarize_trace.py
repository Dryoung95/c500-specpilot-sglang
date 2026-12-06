import collections
import gzip
import json
import sys
from pathlib import Path

events = json.load(gzip.open(sys.argv[1], "rt"))["traceEvents"]
groups = collections.defaultdict(list)
for event in events:
    if event.get("cat") == "gpu_user_annotation" and event["name"].startswith(("step[VERIFY", "step[DRAFT")):
        groups[event["name"]].append((event["tid"], event["ts"], event["ts"] + event["dur"]))

for name, intervals in groups.items():
    totals = collections.Counter()
    for event in events:
        if event.get("cat") != "kernel":
            continue
        start, end = event["ts"], event["ts"] + event["dur"]
        if not any(event["tid"] == tid and lo <= start + 1 and end <= hi + 1 for tid, lo, hi in intervals):
            continue
        key = event["name"]
        if key.startswith("mcblas__Mck_bf16gemm"):
            key = "mcblas BF16 GEMM"
        totals[key] += event["dur"]
    elapsed = totals.total()
    print(json.dumps({"stage": name, "annotated_intervals": len(intervals),
                      "summed_kernel_ms": elapsed / 1000,
                      "top": [{"kernel": key, "ms": t / 1000, "share": t / elapsed}
                              for key, t in totals.most_common(12)]}, ensure_ascii=False))
