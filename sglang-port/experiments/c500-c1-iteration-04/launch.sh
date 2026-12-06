#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
prior="$root/../c500-c1-iteration-03"
arm=${1:?use replay or control}
output=${2:-$root/$arm}
unset SPECPILOT_D7_ACCEPT SPECPILOT_K_LOGITS_BF16
case "$arm" in
  replay) export SPECPILOT_D7_ACCEPT=1 SPECPILOT_K_LOGITS_BF16=1 ;;
  control) ;;
  *) exit 2 ;;
esac
exec bash "$prior/launch.sh" tail "$output"
