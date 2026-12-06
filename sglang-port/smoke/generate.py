import json
import sys
import time
import urllib.request

prompt = "List the first ten prime numbers, separated by commas. Then explain briefly what a prime number is."
settings = {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True}
body = {"text": prompt, "sampling_params": settings}
req = urllib.request.Request(
    "http://127.0.0.1:30000/generate",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
for trial in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    ids = result["output_ids"]
    if len(ids) != settings["max_new_tokens"]:
        raise RuntimeError(f"expected {settings['max_new_tokens']} token IDs, got {len(ids)}")
    print(json.dumps({"trial": trial, "request": body, "elapsed_s": elapsed,
                      "tok_s": len(ids) / elapsed, "result": result}, ensure_ascii=False), flush=True)
