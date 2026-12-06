#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
arm_dir=$(realpath -m "${1:?usage: run_arm.sh DIR WIDTH [quality+fixed|fixed|profile]}")
width=${2:?tree width, stock, or ar}
suite=${3:-quality+fixed}
mkdir -p "$arm_dir"
test ! -e "$arm_dir/server.log"
source_dir=/data/specpilot-data/issue103-quality-50-tree-wy
cd /data/SpecPilot
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2
export SPECPILOT_DATA=/data/specpilot-data SPECPILOT_WORK="$arm_dir" INFER_VENV=/opt/conda
export CUDA_VISIBLE_DEVICES=0 SPECPILOT_NCCL_PORT=30104

graph=(--cuda-graph-config '{"decode":{"backend":"full","max_bs":1},"prefill":{"backend":"disabled"}}')
case "$width" in
  ar|stock)
    engine=$SPECPILOT_DATA/work/engines/$SPECPILOT_SETTING-stock
    mode=dflash2
    if [[ $width == ar ]]; then
      mode=ar
      graph=()
    fi
    unset SPECPILOT_BLOCK_SIZE SPECPILOT_TREE_MODE SPECPILOT_TREE_GDN SPECPILOT_K_GDN_WY
    ;;
  *)
    engine=${C1_ENGINE:-$SPECPILOT_DATA/work/engines/$SPECPILOT_SETTING-final}
    mode=dflash2
    export SPECPILOT_BLOCK_SIZE="$width" SPECPILOT_TREE_MODE=ddtree
    export SPECPILOT_TREE_GDN=paths SPECPILOT_K_GDN_WY="${SPECPILOT_K_GDN_WY:-1}" SPECPILOT_X4_POST_KV_RESERVE_GIB=0
    ;;
esac
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab"
export PYTHONPATH="$XINFER_ENGINE:$XINFER_LAB"
cp "$engine/TREE_SHA" "$arm_dir/engine-sha.txt"

stop_server() {
    local status=$?
    trap - EXIT
    bash research/scripts/stop.sh 30103 || true
    exit "$status"
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Fixed C1 long-context requests need room for 4096 input + 256 output + verify reservation.
args=( --context-length 8192 --max-total-tokens 8192 )
if [[ "$suite" == "quality-only" ]]; then
    args=()
fi
if [[ "$suite" == "profile" || "$suite" == "prefix-trace" || "$suite" == "root-probe" ]]; then
    export SPECPILOT_C500_VERIFY_TRACE=1
fi

bash research/scripts/serve.sh "$mode" 30103 "$arm_dir/server.log" "${graph[@]}" "${args[@]}"
mx-smi > "$arm_dir/device-ready.log"

if [[ "$suite" == "screen" ]]; then
    /opt/conda/bin/python -u "$root/screen.py" "$arm_dir"
fi

if [[ "$suite" == "prefix-trace" ]]; then
    /opt/conda/bin/python -u "$root/prefix_trace.py" "$arm_dir"
fi

if [[ "$suite" == "root-probe" ]]; then
    /opt/conda/bin/python -u "$root/root_probe.py" "$arm_dir"
fi

if [[ "$suite" == "branch-state" ]]; then
    /opt/conda/bin/python -u "$root/branch_state_probe.py" "$arm_dir"
fi

if [[ "$suite" == "quality+fixed" || "$suite" == "quality-only" ]]; then
    cp "$source_dir"/{manifest.json,run_quality.py,score_humaneval.py,isolated_python.py,humaneval.jsonl.gz} "$arm_dir/"
    /opt/conda/bin/python -u "$arm_dir/run_quality.py" | tee "$arm_dir/requests.log"
    /usr/bin/python3 "$arm_dir/score_humaneval.py" | tee "$arm_dir/scoring.log"
fi

if [[ "$suite" == "quality+fixed" || "$suite" == "fixed" ]]; then
    /opt/conda/bin/python -u "$root/fixed_c1.py" "$arm_dir/fixed.jsonl" | tee "$arm_dir/fixed.log"
    if [[ "${C1_CHECK_CONTEXT_SWITCH:-0}" == 1 ]]; then
        /opt/conda/bin/python -u "$root/check_route_switch.py" | tee "$arm_dir/route-switch.jsonl"
    fi
elif [[ "$suite" == "profile" ]]; then
    /opt/conda/bin/python -u "$root/fixed_c1.py" "$arm_dir/trace-requests.jsonl" \
        --output-length 128 --rounds 1 --requests 1 --lengths 512 4096 | tee "$arm_dir/trace-requests.log"
elif [[ "$suite" == "kernel-profile" ]]; then
    if ! /opt/conda/bin/python -u "$root/profile_kernels.py" "$arm_dir" > "$arm_dir/kernel-profile.log" 2>&1; then
        echo "Per-kernel trace unavailable; see $arm_dir/kernel-profile.log"
    fi
fi
mx-smi > "$arm_dir/device-end.log"
