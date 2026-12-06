import json
import re
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
c1 = root.parent / "issue103-stream-c1"

def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith("{") and line.endswith("}")]

for c in (1, 8, 32):
    log = c1 / "progress.log" if c == 1 else root / "queue.log"
    for n in (512, 4096):
        rounds = [r for r in rows(log) if r.get("input") == n and r.get("concurrency", 1) == c]
        server = c1 / "server.log" if c == 1 else root / f"server-{n}-c{c}.log"
        text = server.read_text() if server.exists() else ""
        active = [int(m) for m in re.findall(r"Decode batch, #running-req: (\d+)", text)]
        result = {"input": n, "concurrency": c, "rounds": len(rounds),
                  "observed_max_active": max(active, default=None),
                  "failed": sum(r.get("failed", 0) for r in rounds)}
        if len(rounds) == 3 and not result["failed"]:
            result["tok_s"] = statistics.median(r["tok_s"] for r in rounds)
            for field in ("ttft_s", "tpot_ms"):
                result[field] = {q: statistics.median(r[field][q] for r in rounds) for q in ("p50","p99")}
            result["all_rounds_p99_pass"] = all(r["ttft_s"]["p99"] < 5 and r["tpot_ms"]["p99"] < 50 for r in rounds)
        print(json.dumps(result))
print(json.dumps({"stability": [r for r in rows(c1 / "progress.log") if "stability_requests" in r]}))
