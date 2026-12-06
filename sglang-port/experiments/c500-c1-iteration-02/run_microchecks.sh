#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
data=$(realpath "$root/..")
previous="$data/c500-c1-iteration-20261203"
engine="$previous/engine-context-split-packed"
export PYTHONPATH="$engine/python:$engine/lab:$data/shared/maca-python:$previous"
export CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$data/shared/cache/triton"
export SPECPILOT_K_GDN_WY=1 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
python=/opt/conda/bin/python
"$python" -u "$root/tune_wy.py" > "$root/tune-wy.log" 2>&1
"$python" -u "$root/tune_conv.py" > "$root/tune-conv.log" 2>&1
"$python" -u "$root/check_verify_gemm.py" "$data/shared/models/Qwen3.8-27B" > "$root/check-verify-gemm.log" 2>&1
