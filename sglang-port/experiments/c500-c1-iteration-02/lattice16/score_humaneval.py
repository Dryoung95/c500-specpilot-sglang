import gzip
import json
import re
import secrets
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
with gzip.open(root / "humaneval.jsonl.gz", "rt") as handle:
    official = {r["task_id"]: r for r in map(json.loads, handle)}
rows = [r for r in map(json.loads, (root / "results.jsonl").open()) if r["id"].startswith("HumanEval/")]
assert len(rows) == 10

def test(code, task, jail):
    marker = secrets.token_hex(16)
    source = f"{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\nprint({marker!r})\n"
    try:
        result = subprocess.run(
            ["/usr/bin/python3", "-I", str(root / "isolated_python.py"), jail],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=6, input=source, env={"PATH": "/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if result.returncode == 0 and marker in result.stdout.splitlines():
        return True, "passed"
    return False, result.stderr.strip().splitlines()[-1] if result.stderr.strip() else f"exit {result.returncode}"

scores = []
with tempfile.TemporaryDirectory() as jail:
    for row in rows:
        task = official[row["id"]]
        ok, reason = test(task["prompt"] + task["canonical_solution"], task, jail)
        assert ok, (row["id"], reason)
        final = row["text"].rsplit("</think>", 1)[-1]
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", final, re.S)
        candidates = [code for code in blocks if re.search(r"^\s*def\s+" + re.escape(task["entry_point"]) + r"\(", code, re.M)]
        ok, reason = test(candidates[-1], task, jail) if candidates else (False, "no complete function block")
        scores.append(dict(id=row["id"], correct=ok, reason=reason,
                           finish_reason=row["meta_info"]["finish_reason"]["type"]))
(root / "humaneval-scores.json").write_text(json.dumps(scores, indent=2) + "\n")
print(sum(s["correct"] for s in scores), "/", len(scores))
print([s for s in scores if not s["correct"]])
