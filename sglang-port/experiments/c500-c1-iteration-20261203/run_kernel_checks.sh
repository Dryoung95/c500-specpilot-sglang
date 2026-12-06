#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
data=/data/specpilot-data
base=$data/work/engines/c500_cl_qwen38-27b_dflash2-final
export CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$data/shared/cache/triton"
case ${1:?use ancestors or split-attention} in
    ancestors|packed-ancestors)
        if [[ $1 == packed-ancestors ]]; then
            engine=$root/engine-packed-ancestors
        else
            engine=$root/engine-shared-ancestors
        fi
        export SPECPILOT_K_GDN_WY=1 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
        test_script=$root/check_wy_ancestors.py
        extra=("$base/python/sglang/srt/speculative/specpilot_tree_gdn.py")
        ;;
    split-attention)
        engine=$root/engine-split-attention
        test_script=$root/check_split_attention.py
        extra=()
        ;;
    *)
        exit 2
        ;;
esac
export PYTHONPATH="$engine/python:$engine/lab:$data/shared/maca-python"
exec /opt/conda/bin/python -u "$test_script" "${extra[@]}"
