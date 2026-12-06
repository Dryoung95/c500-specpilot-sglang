import json
import random
import statistics
import subprocess
import time
from pathlib import Path

import requests

session = requests.Session()

def run(length, index):
    rng = random.Random(10103 + index)
    ids = [rng.randrange(1000, 20000) for _ in range(length)]
    start = time.monotonic()
    first = last = None
    count = 0
    with session.post("http://127.0.0.1:30103/generate", stream=True, timeout=120,
                      json={"input_ids": ids, "stream": True, "sampling_params": {
                          "temperature": 0, "top_k": 1, "max_new_tokens": 256, "ignore_eos": True}}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            meta = event["meta_info"]
            tokens = meta.get("completion_tokens", 0)
            if tokens > count:
                now = time.monotonic()
                if first is None:
                    first = now
                    assert tokens == 1, tokens
                last = now
                count = tokens
    assert count == 256 and meta["prompt_tokens"] == length and meta["cached_tokens"] == 0, meta
    return dict(input=length, index=index, tokens=count, ttft_s=first-start,
                tpot_ms=1000*(last-first)/(count-1), elapsed_s=time.monotonic()-start)

for length in (512, 4096):
    run(length, -1)
    for rep in range(1, 4):
        start = time.monotonic()
        rows = []
        with open(f"{length}-r{rep}.jsonl", "w") as out:
            for i in range(120):
                row = run(length, i)
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
        summary = {"input": length, "round": rep, "tok_s": 30720/(time.monotonic()-start)}
        for field in ("ttft_s", "tpot_ms"):
            values = [r[field] for r in rows]
            summary[field] = {"p50": statistics.median(values), "p99": statistics.quantiles(values,n=100,method="inclusive")[98]}
        print(json.dumps(summary), flush=True)

start = time.monotonic()
with open("stability.jsonl", "w") as out:
    i = 0
    while time.monotonic() - start < 1800:
        row = run(4096, i)
        if i % 5 == 0:
            sample = subprocess.run(["mx-smi"], capture_output=True, text=True, check=True, timeout=10)
            row["memory_sample"] = next(line.strip() for line in sample.stdout.splitlines()
                                        if "/65536 MiB" in line)
        print(json.dumps(row), file=out, flush=True)
        i += 1
print(json.dumps({"stability_requests": i,"seconds": time.monotonic()-start}),flush=True)
