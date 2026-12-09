#!/bin/bash
# Wait until TA-OPD has finished eval AND deleted its checkpoint, then run TIDE.
# This avoids the old fallback that could start TIDE before TA-OPD's checkpoint
# was removed (which would leave two 3.3G checkpoints on disk).
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
WAIT=$REPO/outputs/taopd_T1p1_20261119/WEIGHTS_DELETED.txt
L=$REPO/outputs/logs/tide_T1p1_20261119
mkdir -p "$L"
echo "[$(date '+%F %T')] waiting for $WAIT" >> "$L/wait_after_taopd.log"
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ $(( $(date +%s) - start )) -gt 43200 ]; then
    echo "[$(date '+%F %T')] timeout waiting for TA-OPD weights deletion" >> "$L/wait_after_taopd.log"
    exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] TA-OPD done; starting TIDE" >> "$L/wait_after_taopd.log"
bash "$REPO/scripts/analysis/run_tide_20261119.sh"
