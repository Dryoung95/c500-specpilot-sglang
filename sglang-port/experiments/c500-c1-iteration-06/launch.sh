#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
temp=${1:?temperature}
out=${2:?output directory}
suite=${3:-screen}
export C1_ENGINE="$r/../c500-c1-iteration-04/engine-norm-exact" SPECPILOT_C500_VERIFY_NORM=1
export SPECPILOT_C500_SPLIT_TREE_ATTN=1 SPECPILOT_C500_SPLIT_MIN_PROMPT=2048
export SPECPILOT_D8_ATTN_SPLITS=8 SPECPILOT_C500_REUSE_WY_ANCESTORS=1
export SPECPILOT_DB_RA_CONV=tm SPECPILOT_DB_RA_CONV_PAR1=1 SPECPILOT_DB_RA_NOSPLIT=1
export SPECPILOT_X4_WY_BV=32 SPECPILOT_X4_WY_WARPS=4 SPECPILOT_D4_TAILSKIP=1
export SPECPILOT_TREE_TEMP="$temp"
unset SPECPILOT_TREE_TEMPS SPECPILOT_D3M_CALIB SPECPILOT_X4_DRAFT_BLOCK
exec bash "$r/run_arm.sh" "$out" 32 "$suite"
