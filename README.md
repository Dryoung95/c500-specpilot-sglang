# SpecPilot on MetaX C500 with SGLang

单张 64 GiB MetaX C500 上运行 Qwen3.8-27B BF16 和 DFlash2。项目从 SpecPilot 提交 `1058dc29481150e66ae11b8e8cf55ed60caf254a` 迁移到 MACA SGLang，实权重跑通纯 AR、stock DFlash2 链式验证及 SpecPilot 32 节点树验证。后续优化集中在单卡单并发。[上游 SpecPilot README](README.upstream.md) · [C500 配置](settings/c500_cl_qwen38-27b_dflash2/config.json)

## 已测结果

同一张卡、同一批 50 题、C1 贪心，每题上限 2,048 个新 token。倍数按 50 条请求的累计客户端耗时计算。

| 配置 | 耗时 | 通过 | 输出 token | 相对纯 AR |
| --- | ---: | ---: | ---: | ---: |
| SGLang BF16 纯 AR | 1031.75 s | 44/50 | 21,736 | 1.00× |
| SGLang stock DFlash2 | 347.58 s | 45/50 | 20,820 | 2.97× |
| 初版 Tree-WY | 301.46 s | 46/50 | 22,668 | 3.42× |
| 当前 C1 保留版 | 256.67 s | 46/50 | 22,668 | **4.02×** |

保留版相对同卡 stock DFlash2 为 1.35×。与上一版树验证的完整 token ID 一致数为 50/50，与同批纯 AR 为 21/50。固定 256 输出、512 和 4096 输入时分别测到 83.53 和 36.54 tok/s。定长两档的 24 条输出也全部与上一版树验证一致。[50 题与定长详情](sglang-port/experiments/c500-c1-iteration-04/C1-REPORT.md)

- Issue #103 的冻结纯 AR 数据覆盖 C1/C8/C32 六档定长性能、30 分钟 C1 长稳及 230 道质量题。质量通过 213/230。[基线报告和逐请求结果](sglang-port/baselines/issue-103-v1/README.md)
- 早期固定 20 题的严格对照实测 20/20 条完整输出与 AR 一致，最高单轮逐题吞吐比几何平均为 1.746×。同一工作负载的早期 Tree-WY 版本测到 3.752×，输出一致 4/20。[严格对照](sglang-port/README.md) · [早期 Tree-WY](sglang-port/results/tree-wy-ieee/README.md)
- SpecBlock 分支原型实测没有通过正确性门槛。真实激活重放定位到，树节点换行会改变 GDN WY 门控求和的末位结果。固定顺序和 FP64 累加可消除单层样例差异，整模初筛仍有分叉。[分支试验和 GDN 诊断](sglang-port/experiments/c500-c1-confidence/C1-SPECBLOCK-REPORT.md)

## 在 C500 上复跑

在 MACA SGLang 镜像中设置数据目录和镜像 Python，按配置下载或复用两套固定 revision。镜像提供 MACA PyTorch、Triton 和 `sgl_kernel`。

```bash
export SPECPILOT_DATA="$HOME/specpilot-data"
export INFER_VENV=/opt/conda
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2
export SPECPILOT_WORK="$SPECPILOT_DATA/c1-recheck"

"$INFER_VENV/bin/python" -m pip install --no-deps \
    --target "$SPECPILOT_DATA/shared/maca-python" \
    -r "settings/$SPECPILOT_SETTING/requirements-maca.txt"
bash scripts/download_models.sh "$SPECPILOT_SETTING"
bash scripts/serve_c500_c1.sh 0 30103

output=$(mktemp -d "$SPECPILOT_WORK/results.XXXXXX")
"$INFER_VENV/bin/python" sglang-port/experiments/c500-c1-confidence/screen.py "$output"
bash scripts/stop.sh 30103
```

原三个模式沿用 `bash scripts/serve.sh c500_cl_qwen38-27b_dflash2 ar|stock|final 0`，每次选择一个模式。C1 专用入口从基础 final 组装并校验保留版本的引擎哈希。[迁移说明](settings/c500_cl_qwen38-27b_dflash2/README.md) · [源码、实验记录与复跑流程](sglang-port/experiments/README.md)

发布版从源码重新组装后，用实权重完成 18 条筛选请求，2,304 个输出 token 和 389 轮验证均与冻结记录一致。[本次发布验证](sglang-port/experiments/release-check/release-verification.json)
