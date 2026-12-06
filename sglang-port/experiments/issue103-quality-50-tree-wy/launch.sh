#!/usr/bin/env bash
set -euo pipefail
cd /data/SpecPilot
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2 SPECPILOT_DATA=/data/specpilot-data SPECPILOT_WORK=/data/specpilot-data/issue103-quality-50-tree-wy INFER_VENV=/opt/conda
engine=/data/specpilot-data/work/engines/c500_cl_qwen38-27b_dflash2-final
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab" PYTHONPATH="$engine/python:$engine/lab" CUDA_VISIBLE_DEVICES=0 SPECPILOT_NCCL_PORT=30104
export SPECPILOT_BLOCK_SIZE=32 SPECPILOT_TREE_MODE=ddtree SPECPILOT_TREE_GDN=paths SPECPILOT_K_GDN_WY=1 SPECPILOT_X4_POST_KV_RESERVE_GIB=0
trap 'bash research/scripts/stop.sh 30103' EXIT
bash research/scripts/serve.sh dflash2 30103 "$SPECPILOT_WORK/server.log" --cuda-graph-config '{"decode":{"backend":"full","max_bs":1},"prefill":{"backend":"disabled"}}'
/opt/conda/bin/python -u "$SPECPILOT_WORK/run_quality.py" | tee "$SPECPILOT_WORK/requests.log"
