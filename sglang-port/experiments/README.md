# C500 实验记录

| 内容 | 记录 |
| --- | --- |
| 初次移植的 AR、stock、final | [环境](../smoke/environment.log) · [实权重试跑与 token ID](../smoke/smoke-summary.jsonl) |
| 23 题探索与 50 题复跑 | [23 题 AR](issue103-quality-23) · [23 题 Tree-WY](issue103-quality-23-tree-wy) · [50 题 stock](issue103-quality-50-stock-c1) · [50 题 Tree-WY](issue103-quality-50-tree-wy) |
| 长输入分块注意力、树宽、GDN 祖先位图 | [首轮单并发实验](c500-c1-iteration-20261203/C1-REPORT.md) |
| 时间主序 GDN 卷积、WY 分块 | [卷积与 WY](c500-c1-iteration-02/C1-REPORT.md) |
| 快速树接受、尾轮跳过、候选校准 | [尾轮和树排序](c500-c1-iteration-03/C1-REPORT.md) |
| 保留 MACA 归约的 RMSNorm 融合 | [4.02× 保留版](c500-c1-iteration-04/C1-REPORT.md) · [基线至保留版补丁](../repro/c500-c1-4.02x.patch) |
| 投影、mcblasLt、W12 和 LM head | [算子实测](c500-c1-iteration-05/GEMM-REPORT.md) |
| 草稿候选、SpecBlock 动态分支和分叉原因 | [树打分温度](c500-c1-iteration-06/C1-TREE-SCREEN.md) · [候选审计](c500-c1-iteration-07/C1-DRAFT-AUDIT.md) · [SpecBlock 原型](c500-c1-confidence/C1-SPECBLOCK-REPORT.md) |

## 50 题质量和两档定长复跑

在仓库根目录运行，先完成首页的模型准备和 C1 启动。下面用冻结的 50 题提示词和判分方式。HumanEval 评分沿用本机隔离脚本，需要能调用 `chroot`、切换到非特权 UID 和使用 `libseccomp.so.2`。测试数据文件的 SHA-256 见冻结基线。[HumanEval 数据校验](../baselines/issue-103-v1/quality-source-data.sha256)

```bash
c1_results=$(mktemp -d "$SPECPILOT_WORK/quality-fixed.XXXXXX")
c1_reference=sglang-port/experiments/c500-c1-iteration-04/norm-native-reduction
cp "$c1_reference"/{manifest.json,score_humaneval.py,isolated_python.py,run_quality.py} "$c1_results/"
SPECPILOT_QUALITY_MODEL="$SPECPILOT_DATA/shared/models/Qwen3.8-27B" \
  "$INFER_VENV/bin/python" "$c1_results/run_quality.py"
"$INFER_VENV/bin/python" sglang-port/experiments/c500-c1-iteration-20261203/fixed_c1.py "$c1_results/fixed.jsonl"
# Put the official HumanEval.jsonl.gz in "$c1_results/humaneval.jsonl.gz" before scoring.
/usr/bin/python3 "$c1_results/score_humaneval.py"
```

## 数值定位复跑

归档中的旧实验启动脚本保留了当时的 `/data` 路径。引擎用基础源码和补丁组装，已记录 [引擎哈希](engine-hashes.json)。W12 微测用到队友的 MACA 扩展源码，仓库提供我们的微测脚本与日志。SpecBlock 原型复跑使用本目录下的分支补丁和 C500 引擎。

已归档最早分叉点的两份逐层重放输入。它们保留第 2 层的 Q/K/V、状态、掩码和输出，其他层的对比结果见逐层摘要。草稿候选格保存为 gzip，重放脚本可直接读取。完整激活可用插桩脚本重抓。[重放输入与脚本](c500-c1-confidence) · [逐层摘要](c500-c1-confidence/exact-stage-summary.json)

在 MACA 镜像中，使用空闲 C500 重放已记录的第 2 层输入。命令从归档补丁组装两个临时引擎。

```bash
confidence="$PWD/sglang-port/experiments/c500-c1-confidence"
probe_work=$(mktemp -d "${TMPDIR:-/tmp}/c500-gdn-replay.XXXXXX")
python3 sglang-port/repro/build_c500_c1.py "$probe_work/reference"
git -C "$probe_work/reference" apply "$confidence/confidence-branch.patch"
cp -a "$probe_work/reference" "$probe_work/candidate"
git -C "$probe_work/candidate" apply "$confidence/gdn-verifier-replay.patch"
PYTHONPATH="$probe_work/candidate/python:$probe_work/candidate/lab" \
    SPECPILOT_GDN_REFERENCE_ENGINE="$probe_work/reference" \
    SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4 \
    "$INFER_VENV/bin/python" "$confidence/replay_gdn_paths.py" \
    "$confidence/exact-stage-0" "$confidence/exact-stage-0.8"
```
