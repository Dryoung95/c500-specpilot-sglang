#!/usr/bin/env bash
set -euo pipefail
cd /data/SpecPilot
export SPECPILOT_DATA=/data/specpilot-data SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2
log_dir=/data/specpilot-c500-logs
mode=${1:?mode}
label=${3:-$mode}
while true; do
  mx-smi | awk -v t="$(date +%FT%T.%N)" '/MiB.*Available/{print t, $0; fflush()}'
  sleep 0.5
done > "$log_dir/$label-mx-smi.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; bash scripts/stop.sh 30000' EXIT
bash scripts/serve.sh "$SPECPILOT_SETTING" "$mode" 0
python "$log_dir/generate.py" "${2:-1}"

if [[ ${4:-} == teacher ]]; then
  python "$log_dir/teacher_force.py" > "$log_dir/$mode-teacher-force.jsonl"
fi
