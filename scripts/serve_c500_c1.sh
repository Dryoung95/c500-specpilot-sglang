#!/usr/bin/env bash
# Launch the frozen 4.02x single-request configuration. Stop with scripts/stop.sh PORT.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
gpu=${1:-0}
port=${2:-30103}
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2
source "$repo/research/env.sh" > /dev/null

engine="$SPECPILOT_WORK/engines/$SPECPILOT_SETTING-c1"
python3 "$repo/sglang-port/repro/build_c500_c1.py" "$engine"
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab"
export PYTHONPATH="$XINFER_ENGINE:$XINFER_LAB"
export CUDA_VISIBLE_DEVICES="$gpu" SPECPILOT_NCCL_PORT="$((port + 1))"
export SPECPILOT_BLOCK_SIZE=32 SPECPILOT_TREE_MODE=ddtree SPECPILOT_TREE_GDN=paths
export SPECPILOT_K_GDN_WY=1 SPECPILOT_X4_POST_KV_RESERVE_GIB=0
export SPECPILOT_C500_VERIFY_NORM=1 SPECPILOT_C500_SPLIT_TREE_ATTN=1 SPECPILOT_C500_SPLIT_MIN_PROMPT=2048
export SPECPILOT_D8_ATTN_SPLITS=8 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
export SPECPILOT_DB_RA_CONV=tm SPECPILOT_DB_RA_CONV_PAR1=1 SPECPILOT_DB_RA_NOSPLIT=1
export SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4 SPECPILOT_D4_TAILSKIP=1
export SPECPILOT_TREE_TEMP=1
unset SPECPILOT_D3M_CALIB SPECPILOT_X4_DRAFT_BLOCK SPECPILOT_TREE_TEMPS
exec bash "$repo/research/scripts/serve.sh" dflash2 "$port" "$SPECPILOT_WORK/logs/c500-c1-$port.log" \
    --cuda-graph-config '{"decode":{"backend":"full","max_bs":1},"prefill":{"backend":"disabled"}}' \
    --context-length 8192 --max-total-tokens 8192
