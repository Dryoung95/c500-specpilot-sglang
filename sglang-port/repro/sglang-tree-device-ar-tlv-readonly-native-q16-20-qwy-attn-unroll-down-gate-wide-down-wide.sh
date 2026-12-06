#!/usr/bin/env bash
set -euo pipefail
cd /data/SpecPilot
export SPECPILOT_DATA=/data/specpilot-data
export SPECPILOT_WORK=/data/specpilot-data/tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide
setting=c500_cl_qwen38-27b_dflash2
logs=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
config=settings/$setting/config.json
engine=$SPECPILOT_WORK/engines/$setting-final
result=$SPECPILOT_WORK/bench/c500-sglang-tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide.json
test ! -e "$SPECPILOT_DATA/work/run/server_30000.pgid"
mkdir -p "$SPECPILOT_WORK/engines" "$SPECPILOT_WORK/bench"
cp "$config" "$logs/tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide-base-config.json"
trap 'bash scripts/stop.sh 30000; cp "$logs/tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide-base-config.json" "$config"' EXIT
python - "$config" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
config = json.loads(path.read_text())
config["final"]["block_size"] = 16
config["final"]["env"]["SPECPILOT_D8R_TLV"] = "1"
config["final"]["env"]["SPECPILOT_K_GDN_WY"] = "0"
path.write_text(json.dumps(config, indent=2) + "\n")
PY
python scripts/build_engine.py "$setting" final "$engine"
python "$logs/install-tree-decode-attention.py" "$engine/python/sglang/srt/layers/attention/triton_backend.py" --device-metadata
python "$logs/install-tree-beta-trace.py" "$engine/python/sglang/srt/speculative/specpilot_tree_gdn.py"
sed -i "s/BV = min(triton.next_power_of_2(V), 32)/BV = min(triton.next_power_of_2(V), 8)/" "$engine/python/sglang/srt/speculative/specpilot_tree_gdn.py"
python "$logs/install-path-warps.py" "$engine/python/sglang/srt/speculative/specpilot_tree_gdn.py"
python "$logs/install-path-fused-qk-branchless.py" "$engine/python/sglang/srt/speculative/specpilot_tree_gdn.py"
python - "$engine/python/sglang/srt/speculative/specpilot_tree_gdn.py" <<'PY_QWY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
code = path.read_text()
anchor = "    if _K_GDN_WY:"
assert code.count(anchor) == 1
code = code.replace(anchor, '''    from sglang.srt.speculative.specpilot_d8_tlv import q_active

    if _K_GDN_WY or q_active():''')
compile(code, str(path), "exec")
path.write_text(code)
PY_QWY
python "$logs/install-maca-ar-rmsnorm-verify.py" "$engine"
python "$logs/install-graph-verify-gated-layout.py" "$engine"
python "$logs/install-maca-ar-projections-ba-grouped.py" "$engine"
python - "$engine/python/sglang/srt/layers/quantization/unquant.py" <<'PY_Q'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
anchor = "    from sglang.srt.layers.maca_ar_rmsnorm import target_verify"
assert source.count(anchor) == 1
source = source.replace(anchor, anchor + '''
    from sglang.srt.speculative.specpilot_d8_tlv import q_active

    if q_active():
        return F.linear(x, weight, bias)
''')
compile(source, str(path), "exec")
path.write_text(source)
PY_Q
layers="$engine/python/sglang/srt/layers"
cp "$logs/maca_ar_gemv_unrolled.py" "$layers/"
python - "$layers/quantization/unquant.py" "$logs/c500-mlp-gate-wide-selection.json" <<'PY_MLP'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
tile = tuple(json.loads(Path(sys.argv[2]).read_text())["tile"])
assert len(tile) == 4 and all(type(value) is int for value in tile)
anchor = "            if shape == (5120, 6144):"
assert source.count(anchor) == 1
source = source.replace(anchor, """            if shape == (16384, 5120):
                from sglang.srt.layers.maca_ar_gemv_unrolled import linear as unrolled_linear

                return unrolled_linear(x, weight, output, 16, 16, 4, 10)
            if shape == (14336, 5120):
                from sglang.srt.layers.maca_ar_gemv_unrolled import linear as unrolled_linear

                return unrolled_linear(x, weight, output, 16, 16, 4, 10)
            if shape in {(34816, 5120), (5120, 17408)}:
                from sglang.srt.layers.maca_ar_gemv_unrolled import linear as unrolled_linear

                if shape == (34816, 5120):
                    return unrolled_linear(x, weight, output, *GATE_TILE)
                return unrolled_linear(x, weight, output, 16, 16, 4, 17)
""".replace("*GATE_TILE", ", ".join(map(str, tile))) + anchor)
compile(source, str(path), "exec")
path.write_text(source)
PY_MLP
python "$logs/install-maca-ar-qk-fused-verify.py" "$engine"
python "$logs/install-maca-tree-conv-ar-order.py" "$engine"
python - "$engine/python/sglang/kernels/ops/mamba/causal_conv1d_triton.py" <<'PY_CONV'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
start = source.index("    # STEP 2: assume state_len > seqlen")
end = source.index("    # STEP 3: init accumulator", start)
section = source[start:end]
anchor = "    x_base = x_ptr + (idx_seq * stride_x_seq) + (idx_feats * stride_x_dim)  # [BLOCK_N]\n"
assert section.count(anchor) == 1
section = section.replace(anchor, "")
boundary = section.index("    # The conv_state updates")
source = (source[:start] + section[:boundary] + anchor
          + "    if not (HAS_EAGLE_TREE_CUSTOM_ATTN_MASK and SAVE_INTERMEDIATE):\n"
          + "".join("    " + line if line.strip() else line for line in section[boundary:].splitlines(keepends=True))
          + source[end:])
compile(source, str(path), "exec")
path.write_text(source)
PY_CONV
bash scripts/serve.sh "$setting" final 0
rg -q "C500 tree attention: using device decode metadata" "$SPECPILOT_WORK/logs/server_${setting}_final_30000.log"
screen="$logs/tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide-prefix-screen.jsonl"
: > "$screen"
python "$logs/request-fixed-prefix.py" 'gsm8k-1182#t0' 16 >> "$screen"
python "$logs/request-fixed-prefix.py" 'mbpp-185#t0' 32 >> "$screen"
python "$logs/request-fixed-prefix.py" 'mbpp-250#t0' 48 >> "$screen"
python - "$screen" <<'PY_SCREEN'
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert len(rows) == 3
if any(row["first_difference"] is not None for row in rows):
    raise SystemExit("Two-level verification failed the output prefix screen")
PY_SCREEN
python research/bench/bench.py --tag c500-sglang-tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide --split dev \
  --items-per-suite 4 --first-turn-only --max-new-tokens 2048 --repeats 1 \
  --concurrency 1 --no-full-warmup \
  --tokenizer "$SPECPILOT_DATA/shared/models/Qwen3.8-27B" --out "$result"
python "$logs/check-sglang-correctness.py" "$result" | tee "$logs/tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-gate-wide-down-wide-token-gate.log"
