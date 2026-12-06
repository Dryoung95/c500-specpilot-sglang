#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
prior=$(realpath "$root/../c500-c1-iteration-20261203")
arm=${1:?usage: launch.sh conv|lattice16|packed-projection|wy [result-dir]}
out=${2:-$root/$arm}
export C1_ENGINE="$prior/engine-context-split-packed"
export SPECPILOT_C500_SPLIT_TREE_ATTN=1 SPECPILOT_C500_SPLIT_MIN_PROMPT=2048
export SPECPILOT_D8_ATTN_SPLITS=8 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
unset SPECPILOT_DB_RA_CONV SPECPILOT_DB_RA_CONV_PAR1 SPECPILOT_DB_RA_NOSPLIT
unset SPECPILOT_X4_DRAFT_BLOCK SPECPILOT_X4_WY_BV SPECPILOT_X4_WY_WARPS
unset SPECPILOT_X3_SPLIT_VIEWS SPECPILOT_X3_CONV_BN SPECPILOT_X3_FUSE_BA
case "$arm" in
    conv|packed-projection|wy)
        export SPECPILOT_DB_RA_CONV=tm SPECPILOT_DB_RA_CONV_PAR1=1 SPECPILOT_DB_RA_NOSPLIT=1
        ;;
    lattice16)
        export SPECPILOT_X4_DRAFT_BLOCK=16
        ;;
    *)
        exit 2
        ;;
esac
case "$arm" in
    packed-projection)
        export SPECPILOT_X3_SPLIT_VIEWS=1 SPECPILOT_X3_CONV_BN=32 SPECPILOT_X3_FUSE_BA=1
        ;;
    wy)
        export SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4
        ;;
esac
exec bash "$prior/run_arm.sh" "$out" 32
