# C500 单卡 C1 · SpecBlock 动态分支试验

在 MACA SGLang、Qwen3.8-27B BF16 和原有 DFlash2 上，保留 32 节点验证。参考 SpecBlock 按置信度分配分支的思路，用父节点前两名草稿分数的差值做近似。分差小于 1 时提高非首选候选的展开优先级，路径累计分数仍使用原来的条件概率。SpecBlock 使用训练过的排名头，这轮跑的是分差原型。[SpecBlock 动态分支源码](https://github.com/shiweijiezero/SpecBlock/blob/ce0af8c304023b49732e51d429990e73bb3e5656/sglang-main/python/sglang/srt/speculative/specblock_tree_kernels.py#L46)

## 实权重筛选

9 道题各取原 prompt 和追加冻结输出前 128 token 的 prompt，每条固定生成 128 token，共 18 条请求和 2,304 个输出 token。三档均为 C1、greedy，预热另计。耗时为每档一轮的客户端请求耗时之和。对照耗时取冻结记录，插桩复跑与其 18/18 条输出一致。

| 分支策略 | 验证轮数 | 请求总耗时 | 完整 token 一致 |
| --- | ---: | ---: | ---: |
| 原 32 节点对照 | 389 | 28.14 s | 18/18 |
| 分支加分 0.35 | 391 | 28.46 s | 10/18 |
| 分支加分 0.80 | 403 | 29.10 s | 8/18 |

两档都增加了验证轮数和耗时，未达到进入 50 题回归的门槛。已通过回归的 C1 版本仍是 50 题 256.67 s、46/50，与上一个树验证版的 50/50 道题和 24/24 条定长请求完整 token 一致。相对同批纯 AR 的 1031.75 s 为 4.02×，相对同卡 stock DFlash2 为 1.35×。该版与纯 AR 的完整输出一致数为 21/50。[初筛数据](screen-summary.json) · [冻结回归结果](../c500-c1-iteration-04/C1-REPORT.md)

## 分叉定位

插桩复跑复现了两档全部 18 次首处分叉。按记录的每行目标预测独立走树，得到和 SGLang 相同的接受路径。最早在 MMLU/1 第 12 个输出 token，两个版本的验证根都在位置 149。目标模型对 token 4563 和 22903 的 logits 在对照中同为 27.5，贪心选择 4563。0.8 档把 22903 的 logit 推到 27.625，选择随之翻转。

在 15 个去重分叉点，把完整共同前缀作为新输入，一次 prefill 生成的 next token 在两档加分与对照之间一致。随后选了 0.8 档中 4 个同为验证根的分叉点，重新 prefill 到根节点之前，实际执行第一轮 32 节点树验证。两臂均恢复了原先的根 token，构造了不同的树，4/4 的根预测及可见 top-5 logits 一致。这表明这 4 处差异依赖之前的推测解码过程。[首处分叉与 logits](prefix-differences.json) · [重建前缀后的树验证](root-probe-summary.json)

MMLU/1 第二轮验证在输入位置 142 开始，两臂接受相同的 7 个路径 token，后两个 token 在树中的行号为 5、6 和 6、7。沿对应路径比较逐层激活，最早的差异出现在从 0 编号的第 2 层 GDN 的 WY 输出，两个位置各有 1 个 BF16 元素不同，最大绝对差为 3.73×10⁻⁹。该层的投影及卷积输出逐位一致。差异出现在提交之前。第二轮提交后，最早变动的 GDN 卷积窗口和递推状态在第 10 层，注意力 K/V 在第 11 层。下一轮根预测因此进入了不同的生成轨迹。[逐层激活对照](branch-stage-summary.json) · [提交后的状态与 KV 对照](branch-state-summary.json)

带上在线的实际 Q/K/V 布局、GDN 缓存槽和祖先掩码后，单算子重放与两臂在线输出逐位相同，复现了上述两个 BF16 元素的差异。从当前节点沿父链固定次序累加 FP32 门控项，或先以 FP64 按祖先掩码求和再转回 FP32，都使这条共同路径的 WY 输出逐位一致。两种改动的单层图重放中位数分别为约 125 µs 和 92 µs，原版约 88 µs。该结论来自一个真实前缀的第 2 层。冻结整模对照需要独立检查。最初的重放改变了 QKV 步长和输入状态槽，算子输出与在线不一致，正式对比沿用在线布局和槽位。[逐位重放结果](wy-exact-layout-replay-summary.json) · [布局与缓存槽对照](replay-layout-summary.json) · [CPU 递推对照](cpu-gdn-recurrence-summary.json)

## 验证算子对照

各组都是 18 条定长请求，共 2,304 个输出 token，各计时一轮。一致数按完整 token ID 计。

| GDN 验证方式 | 原选树耗时 / 验证轮数 | 0.8 档耗时 / 验证轮数 | 0.8 档对同验证器的原选树一致 | 原选树对冻结 WY 一致 |
| --- | ---: | ---: | ---: | ---: |
| 原 WY | 28.14 s / 389 | 29.10 s / 403 | 8/18 | 18/18 |
| 逐路径递推 | 53.49 s / 389 | 54.26 s / 384 | 16/18 | 12/18 |
| WY 门控项 FP64 累加 | 28.74 s / 397 | 28.85 s / 397 | 14/18 | 12/18 |
| WY 门控项固定顺序 FP32 累加 | 29.18 s / 396 | 29.13 s / 392 | 15/18 | 11/18 |

三种候选都保留了完整权重和贪心采样。逐路径递推的验证次数略少，耗时较同验证器的原选树仍有上升。两种门控项改动都在单层重放中消除了这处差异，整模仍有分叉。固定顺序 FP32 的 0.8 档只比同验证器对照快 0.05 秒，且有 3 条请求改变了输出。三项均停留在初筛。[逐路径验证结果](path-screen-summary.json) · [FP64 验证结果](wy-fp64-screen-summary.json) · [固定顺序 FP32 验证结果](wy-ordered-screen-summary.json)

## 离线重放

在 18 道题的 36 条定长请求中，筛掉结束附近的轮次，保存了 794 个用于重放的固定前缀。原策略在这些前缀上重建的树结构及接受长度均和实跑一致。留出的 9 道题提供 429 轮。前两名分差小于 0.25 时，首选草稿 token 命中目标的比例为 38.8%。分差至少为 4 时升到 91.6%。这些比例来自现有目标轨迹上可对照的条件候选位置。

开发集 365 轮上选出的最佳规则是给分差小于 2 的第 2–4 名候选加分，强度 0.15。开发集平均接受草稿数从 5.0685 到 5.0712，留出集仍是 4.1958。这批重放固定了对照前缀和候选格，用于筛选规则，端到端耗时取上机数据。[离线重放结果](lattice-replay-summary.json)

当前使用现有的 32 节点配置。后续若做 Qwen3.8-27B 专用排名头，用未参与训练的题目先验证接受长度增益，再做逐 token 和定长时延回归。

## 复跑

试验树源码保存在当前目录的 `engine`，依据 `../c500-c1-iteration-04/engine-norm-exact` 应用分支补丁。另有 `engine-trace`，加入目标 logits 和候选格插桩。两份引擎的 `TREE_SHA` 已核对至实际试验记录。以下在同一父目录创建复跑目录，沿用冻结的 18 条请求对照。

```bash
set -euo pipefail
experiment=/data/specpilot-data/c500-c1-confidence
rerun=$(mktemp -d /data/specpilot-data/c500-c1-confidence-rerun.XXXXXX)
cp "$experiment"/{launch_candidate.sh,run_arm.sh,screen.py,compare_screen.py,prefix_trace.py,compare_prefix_trace.py,replay_lattice.py,root_probe.py} "$rerun/"
for name in engine engine-trace screen-1; do
    ln -s "$(realpath "$experiment/$name")" "$rerun/$name"
done
cd "$rerun"
for boost in 0.35 0.8; do
    SPECPILOT_C500_BRANCH_BOOST="$boost" bash launch_candidate.sh 1 "$PWD/screen-$boost" screen
done
python3 compare_screen.py 0.35 0.8
for boost in 0 0.35 0.8; do
    out="$PWD/trace-$boost"
    if [[ "$boost" == 0 ]]; then
        export SPECPILOT_C500_LATTICE_AUDIT="$out/lattice.jsonl"
    else
        unset SPECPILOT_C500_LATTICE_AUDIT
    fi
    SPECPILOT_C500_BRANCH_BOOST="$boost" C1_ENGINE="$PWD/engine-trace" \
        bash launch_candidate.sh 1 "$out" prefix-trace
done
python3 compare_prefix_trace.py
python3 replay_lattice.py
for boost in 0 0.8; do
    SPECPILOT_C500_BRANCH_BOOST="$boost" bash launch_candidate.sh 1 "$PWD/root-run-$boost" root-probe
done
python3 root_probe.py --compare root-run-0 root-run-0.8
```

[分支补丁](confidence-branch.patch) · [插桩补丁](prefix-trace.patch) · [原始实跑队列](queue.log)

验证算子补丁应用在已加入分支原型的 `engine` 上。在线抓取通过 `build_stage_probe.py` 生成独立引擎，配套脚本按同一请求先跑两组抓取，再做单算子重放。验证初筛命令可在当前实验目录执行。

```bash
cd /data/specpilot-data/c500-c1-confidence
bash queue_verifier_replay.sh "$(date +replay-%Y%m%d-%H%M%S)"
run=$(mktemp -d "$PWD/verify-screen.XXXXXX")
mode=2  # 1 uses fixed-order FP32, 2 uses FP64 gate accumulation.
for boost in 0 0.8; do
    C1_ENGINE="$PWD/engine-path-meta" SPECPILOT_C500_WY_ORDERED_GATES="$mode" \
        SPECPILOT_C500_BRANCH_BOOST="$boost" bash launch_candidate.sh 1 "$run/$boost" screen
done
python3 compare_verifiers.py "${run##*/}/0" "${run##*/}/0.8"
```

[验证算子补丁](gdn-verifier-replay.patch) · [逐层插桩源码](build_stage_probe.py)
