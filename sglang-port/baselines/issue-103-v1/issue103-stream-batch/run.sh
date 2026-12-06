#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
c1=../issue103-stream-c1
while kill -0 1610312 2>/dev/null; do sleep 15; done
if ! rg -q 'stability_requests' "$c1/progress.log"; then
    echo "C1 suite ended without a completed stability record. Inspecting C1 separately."
fi
if curl -fsS --max-time 2 http://127.0.0.1:30103/health >/dev/null 2>&1; then
    echo "Port 30103 is occupied"
    exit 1
fi
cd /data/SpecPilot
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2 SPECPILOT_DATA=/data/specpilot-data SPECPILOT_WORK="$work" INFER_VENV=/opt/conda
engine=/data/specpilot-data/work/engines/c500_cl_qwen38-27b_dflash2-stock
export XINFER_ENGINE="$engine/python" XINFER_LAB="$engine/lab" PYTHONPATH="$engine/python:$engine/lab" CUDA_VISIBLE_DEVICES=0 SPECPILOT_NCCL_PORT=30104
trap 'if [[ -f "$SPECPILOT_WORK/run/server_30103.pgid" ]]; then bash /data/SpecPilot/research/scripts/stop.sh 30103; fi' EXIT
for concurrency in 8 32; do
    for length in 512 4096; do
        budget=$((concurrency * (length + 256)))
        graph="{\"decode\":{\"backend\":\"full\",\"max_bs\":$concurrency},\"prefill\":{\"backend\":\"disabled\"}}"
        log="$work/server-$length-c$concurrency.log"
        if bash research/scripts/serve.sh ar 30103 "$log" --context-length 8192 --max-total-tokens "$budget" --max-running-requests "$concurrency" --cuda-graph-config "$graph"; then
            if ! (cd "$work" && /opt/conda/bin/python -u stream.py "$concurrency" "$length"); then
                echo "FAILED workload $length/256 C$concurrency; see warmup and server logs"
            fi
        else
            echo "FAILED startup $length/256 C$concurrency; see $log"
        fi
        if [[ -f "$SPECPILOT_WORK/run/server_30103.pgid" ]]; then bash /data/SpecPilot/research/scripts/stop.sh 30103; fi
    done
done
