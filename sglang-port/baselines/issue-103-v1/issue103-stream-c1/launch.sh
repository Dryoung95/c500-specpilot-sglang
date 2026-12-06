#!/usr/bin/env bash
set -euo pipefail
cd /data/SpecPilot
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2 SPECPILOT_DATA=/data/specpilot-data SPECPILOT_WORK=/data/specpilot-data/issue103-stream-c1 INFER_VENV=/opt/conda
engine=/data/specpilot-data/work/engines/c500_cl_qwen38-27b_dflash2-stock
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab" PYTHONPATH="$engine/python:$engine/lab" CUDA_VISIBLE_DEVICES=0 SPECPILOT_NCCL_PORT=30104
trap 'bash /data/SpecPilot/research/scripts/stop.sh 30103' EXIT
bash research/scripts/serve.sh ar 30103 "$SPECPILOT_WORK/server.log" --context-length 8192 --max-total-tokens 8192
cd "$SPECPILOT_WORK"
/opt/conda/bin/python -u stream.py | tee progress.log
