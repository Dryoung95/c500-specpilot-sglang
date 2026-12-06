#!/usr/bin/env bash
set -euo pipefail
cd /data/SpecPilot
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2 SPECPILOT_DATA=/data/specpilot-data SPECPILOT_WORK=/data/specpilot-data/issue103-quality-50-stock-c1 INFER_VENV=/opt/conda
engine=/data/specpilot-data/work/engines/c500_cl_qwen38-27b_dflash2-stock
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab" PYTHONPATH="$engine/python:$engine/lab" CUDA_VISIBLE_DEVICES=0 SPECPILOT_NCCL_PORT=30104
trap 'bash research/scripts/stop.sh 30103' EXIT
bash research/scripts/serve.sh dflash2 30103 "$SPECPILOT_WORK/server.log" --cuda-graph-config '{"decode":{"backend":"full","max_bs":1},"prefill":{"backend":"disabled"}}'
/opt/conda/bin/python -u "$SPECPILOT_WORK/run_quality.py" | tee "$SPECPILOT_WORK/requests.log"

/usr/bin/python3 "$SPECPILOT_WORK/score_humaneval.py" | tee "$SPECPILOT_WORK/scoring.log"
