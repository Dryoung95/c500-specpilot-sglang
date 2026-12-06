#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
prior=$(realpath "$root/../c500-c1-iteration-20261203")
arm=${1:?usage: launch.sh sampling|tail|profile|kernel-profile|calib [result-dir]}
output=${2:-$root/$arm}
suite=quality+fixed
export C1_ENGINE="$prior/engine-context-split-packed"
export SPECPILOT_C500_SPLIT_TREE_ATTN=1 SPECPILOT_C500_SPLIT_MIN_PROMPT=2048
export SPECPILOT_D8_ATTN_SPLITS=8 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
export SPECPILOT_DB_RA_CONV=tm SPECPILOT_DB_RA_CONV_PAR1=1 SPECPILOT_DB_RA_NOSPLIT=1
export SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4
unset SPECPILOT_X4_DRAFT_BLOCK SPECPILOT_X3_FUSE_BA SPECPILOT_X3_CONV_BN SPECPILOT_X3_SPLIT_VIEWS
unset SPECPILOT_D4_TAILSKIP SPECPILOT_D3M_CALIB
case "$arm" in
    sampling) export C1_ENGINE="$root/engine-c1" ;;
    tail) export SPECPILOT_D4_TAILSKIP=1 ;;
    profile)
        export C1_ENGINE="$root/engine-c1"
        suite=profile
        ;;
    kernel-profile)
        export C1_ENGINE="$root/engine-c1"
        suite=kernel-profile
        ;;
    calib) export SPECPILOT_D3M_CALIB=1 ;;
    *) exit 2 ;;
esac
exec bash "$root/run_arm.sh" "$output" 32 "$suite"
