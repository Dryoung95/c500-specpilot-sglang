# SpecBlock 可迁移点

核对提交 ce0af8c304023b49732e51d429990e73bb3e5656。参考项目包括两层草稿网络、跨 slot 隐状态注入、多块训练、rank head 与动态分支，以及独立的 Hugging Face 评测与 SGLang worker。公开草稿权重对应 Llama 3.1 8B 和 Qwen3 8B。文档中的 C500 配置位于 HF evaluator 小节。当前项目使用 Qwen3.8-27B + DFlash2 和 MACA SGLang，自身 C1 基线测量独立保留。

先借用 rank head 的决策方式。沿接受路径在相同前缀采集每条父条件边的 top-1 分数、top-1/top-2 差和真实目标 token 的条件排名。先测间隔能否预测分叉，再试低置信度留分支、高置信度延伸主链。总节点数固定为 32，仍由现有 BF16 验证。离线拟合和评估使用不同请求。初筛记录定长输出、首处分叉、验证次数和时间，晋级后做完整 50 题及两档定长回归。

有收益再考虑训练 Qwen3.8-27B 专用的轻量排名头，把跨 slot 和多块训练作为后续方案。使用当前 C1 成绩估算，若每轮成本大致相同，要冲 5×，平均确认约 8 个输出 token/轮，目前约 6.45。新增草稿耗时会提高所需接受长度。

公开参考：[README](https://github.com/shiweijiezero/SpecBlock/blob/ce0af8c304023b49732e51d429990e73bb3e5656/README.md) · [动态分支代码](https://github.com/shiweijiezero/SpecBlock/blob/ce0af8c304023b49732e51d429990e73bb3e5656/sglang-main/python/sglang/srt/speculative/specblock_tree_kernels.py#L45)
