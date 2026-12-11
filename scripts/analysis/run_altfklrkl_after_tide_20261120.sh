#!/bin/bash
# Wait for TIDE to finish eval and delete its checkpoint, then run the
# alternating FKL/RKL experiment (which keeps its weights).
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
WAIT=$REPO/outputs/tide_T1p1_20261119/WEIGHTS_DELETED.txt
L=$REPO/outputs/logs/altfklrkl_t5_s5_T1p1_20261120
mkdir -p "$L"
echo "[$(date '+%F %T')] waiting for $WAIT" >> "$L/wait_after_tide.log"
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ $(( $(date +%s) - start )) -gt 43200 ]; then
    echo "[$(date '+%F %T')] timeout waiting for TIDE weights deletion" >> "$L/wait_after_tide.log"
    exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] TIDE done; starting alternating FKL/RKL" >> "$L/wait_after_tide.log"
bash "$REPO/scripts/analysis/run_altfklrkl_20261120.sh"
