#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for width in 32 16 24; do
    arm="$root/tree-$width"
    mkdir -p "$arm"
    printf '%s tree-%s starting\n' "$(date --iso-8601=seconds)" "$width"
    if bash "$root/run_arm.sh" "$arm" "$width" > "$arm/run.log" 2>&1; then
        printf '%s tree-%s finished\n' "$(date --iso-8601=seconds)" "$width"
    else
        code=$?
        printf '%s tree-%s failed (exit %s)\n' "$(date --iso-8601=seconds)" "$width" "$code"
    fi
done
