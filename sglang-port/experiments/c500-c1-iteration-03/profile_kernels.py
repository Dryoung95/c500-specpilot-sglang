"""Capture uninstrumented GPU kernel names/times via the local SGLang profiler."""
import gzip
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import requests

from fixed_c1 import measure

def main():
    work = Path(sys.argv[1])
    dest = work / "kernel-trace"
    dest.mkdir()
    host = "http://127.0.0.1:30103"
    with requests.Session() as s:
        measure(s, host + "/generate", 512, 0, 48)
        response = s.post(host + "/start_profile", json=dict(
            output_dir=str(dest), num_steps=8, activities=["CPU", "GPU"],
            with_stack=False, record_shapes=True,
        ), timeout=30)
        response.raise_for_status()
        result = measure(s, host + "/generate", 512, 0, 128)
        print("profile request", {k: v for k, v in result.items() if k != "output_ids"})
    paths = sorted(dest.glob("*.json*"))
    if not paths:
        raise RuntimeError("SGLang profiler did not generate a trace")
    kernels = defaultdict(list)
    observed = Counter()
    for path in paths:
        reader = gzip.open if path.suffix == ".gz" else open
        with reader(path, "rt") as handle:
            for evt in json.load(handle).get("traceEvents", []):
                cat = evt.get("cat", "")
                observed[cat] += 1
                if "kernel" in cat.lower() and evt.get("dur", 0) > 0:
                    name = re.sub(r"\s+", " ", evt["name"])
                    kernels[name].append(evt["dur"])
    summary = [
        {"name": name, "calls": len(durations), "total_us": sum(durations),
         "median_us": statistics.median(durations)}
        for name, durations in kernels.items()
    ]
    summary.sort(key=lambda row: -row["total_us"])
    (work / "kernel-summary.json").write_text(json.dumps(dict(categories=observed, kernels=summary), indent=2) + "\n")
    print(f"{len(kernels)} distinct GPU kernels in {len(paths)} files")
    if not kernels:
        raise RuntimeError("The MACA profiler did not record CUDA Graph GPU kernel events")


if __name__ == "__main__":
    main()
