#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
tag=${1:-replay-stage-full}

for boost in 0 0.8; do
    out="$root/$tag-$boost"
    mkdir "$out"
    echo "$(date -Iseconds) capture boost=$boost"
    SPECPILOT_C500_BRANCH_STAGE_DIR="$out" SPECPILOT_C500_BRANCH_BOOST="$boost" \
        C1_ENGINE="$root/engine-branch-stage-full" \
        bash launch_candidate.sh 1 "$out" branch-state > "$out/run.log" 2>&1
done
/opt/conda/bin/python branch_stage_probe.py "$tag-0" "$tag-0.8" > "$tag-summary.json"

PYTHONPATH="$root/engine-path-meta/python:$root/engine-path-meta/lab" \
    SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4 \
    /opt/conda/bin/python replay_gdn_paths.py "$tag-0" "$tag-0.8" \
    > "$tag-wy-summary.json" 2> "$tag-wy.log"
