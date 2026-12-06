import json
import random
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import requests

local = threading.local()

def run(length, index):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    rng = random.Random(10103 + index)
    ids = [rng.randrange(1000, 20000) for _ in range(length)]
    start = time.monotonic()
    first = last = None
    count = 0
    with local.session.post("http://127.0.0.1:30103/generate", stream=True, timeout=600,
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


concurrency, length = map(int, sys.argv[1:3])
probe_only = len(sys.argv) > 3

def checked(index):
    try:
        return run(length, index)
    except Exception as error:
        return {"index": index, "error": repr(error)}

with ThreadPoolExecutor(max_workers=concurrency) as pool:
    warmup = list(pool.map(checked, range(-concurrency, 0)))
    Path(f"{length}-c{concurrency}-warmup.json").write_text(json.dumps(warmup, indent=2))
    if any("error" in row for row in warmup):
        raise SystemExit("Concurrent warmup failed")
    if not probe_only:
        for rep in range(1, 4):
            start = time.monotonic()
            with open(f"{length}-c{concurrency}-r{rep}.jsonl", "w") as out:
                rows = []
                for row in pool.map(checked, range(120)):
                    print(json.dumps(row), file=out, flush=True)
                    rows.append(row)
            wall = time.monotonic() - start
            good = [r for r in rows if "error" not in r]
            summary = dict(input=length, concurrency=concurrency, round=rep,
                           wall_s=wall, successful=len(good), failed=len(rows)-len(good),
                           tok_s=sum(r["tokens"] for r in good)/wall,
                           qualified_per_s=sum(r["ttft_s"]<5 and r["tpot_ms"]<50 for r in good)/wall)
            if len(good) >= 2:
                for field in ("ttft_s", "tpot_ms"):
                    values = [r[field] for r in good]
                    summary[field] = dict(p50=statistics.median(values),
                                          p99=statistics.quantiles(values,n=100,method="inclusive")[98])
            print(json.dumps(summary), flush=True)
