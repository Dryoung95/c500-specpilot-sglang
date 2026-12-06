import json
import re
import statistics
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
c1 = root.parent / "issue103-stream-c1"
raw = subprocess.check_output(["python", str(root / "summarize.py")], text=True)
entries = [json.loads(line) for line in raw.splitlines()]
matrix, stability = entries[:-1], entries[-1]["stability"]
report = Path("/data/issue-103-sglang-status-comment.md")
previous = report.read_text()
quality = previous[previous.index("### 230 题质量基线"):]
queue = (root / "queue.log").read_text()
progress = (c1 / "progress.log").read_text()
lines = [
    "## #103 单卡 SGLang 基线 · C500 / Qwen3.8-27B BF16 AR",
    "",
    "单张 MetaX C500 64 GiB，MACA SGLang 纯 AR，关闭推测解码、量化和 Radix 前缀缓存。定长性能通过本机 HTTP/SSE 测量，贪心解码，`ignore_eos` 固定输出 256 token。计划每档 120 请求 × 3 轮，预热另计。",
    "",
    "| 输入 / 输出 | 客户端并发 | 实测 decode 活跃峰值 | 输出 tok/s | TTFT P50 / P99 (s) | TPOT P50 / P99 (ms) | 达标请求/s | 三轮均达标 |",
    "|---|---:|---:|---:|---:|---:|---:|---|",
]
total = success = tokens = valid = 0
for row in matrix:
    length = row["input"]
    c = row["concurrency"]
    payloads = []
    round_rates = []
    for rep in range(1, 4):
        path = c1 / f"{length}-r{rep}.jsonl" if c == 1 else root / f"{length}-c{c}-r{rep}.jsonl"
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [record["index"] for record in records] == list(range(len(records))), path
        assert len(records) <= 120
        payloads.extend(records)
        good = [r for r in records if "error" not in r]
        assert all(r["input"] == length and r["tokens"] == 256 for r in good)
        raw_log = progress if c == 1 else queue
        summaries = [json.loads(line) for line in raw_log.splitlines() if line.startswith("{")]
        summary = next((s for s in summaries if s.get("input") == length and s.get("concurrency", 1) == c and s.get("round") == rep), None)
        if summary is not None and summary["tok_s"]:
            wall = summary.get("wall_s", len(good) * 256 / summary["tok_s"])
            round_rates.append(sum(r["ttft_s"] < 5 and r["tpot_ms"] < 50 for r in good) / wall)
    good = [r for r in payloads if "error" not in r]
    total += len(payloads)
    success += len(good)
    tokens += sum(r["tokens"] for r in good)
    status = f"{row['rounds']}/3 轮，{len(good)}/{len(payloads)} 请求成功"
    if not payloads:
        failure = next((line for line in queue.splitlines() if re.search(fr"{length}/256 C{c}\b", line)), "")
        status = "启动失败" if "startup" in failure else "预热失败" if failure else "未完成"
    if "tok_s" in row and len(good) == 360:
        valid += 1
        ttft = row["ttft_s"]
        tpot = row["tpot_ms"]
        rate = statistics.median(round_rates)
        cells = (f'{row["tok_s"]:.2f}', f'{ttft["p50"]:.3f} / {ttft["p99"]:.3f}',
                 f'{tpot["p50"]:.2f} / {tpot["p99"]:.2f}', f"{rate:.3f}",
                 "是" if row["all_rounds_p99_pass"] else "否")
    else:
        cells = ("—", "—", "—", "—", status)
    lines.append(f'| {length} / 256 | {c} | {row["observed_max_active"] or "—"} | ' + " | ".join(cells) + " |")
lines += ["", f"完成 {valid}/6 档的三轮有效计时，共记录 {total:,} 条计时请求，成功 {success:,} 条，输出 {tokens:,} 个 token。各指标按轮计算后取中位。达标请求需同时满足 TTFT < 5 s 和 TPOT < 50 ms。末列按各轮 P99 分别判定。",
          "", "并发列为客户端设定值，服务端 decode 活跃数以日志采样为准。本次性能客户端未保存输出 token 序列，三轮整序列复现率待测。", ""]
if stability:
    records = [json.loads(line) for line in (c1 / "stability.jsonl").read_text().splitlines()]
    memory = [int(re.search(r"(\d+)/65536", r["memory_sample"])[1]) for r in records if "memory_sample" in r]
    lines += [f"**长稳**　4096/256、C1 连续运行 {stability[-1]['seconds']:.0f} 秒，完成 {len(records)} 个请求。"
              f"显存采样 {len(memory)} 次，范围 {min(memory):,}–{max(memory):,} MiB。", ""]
lines.append(quality)
report.write_text("\n".join(lines))
print(report)
