#!/bin/bash
# Wait for phase 1 (HL/LH) to finish, then run phase 2 (HH/LL + all-8 merge).
# If phase 1 reports a failure, exit without starting phase 2.
set -u

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
TASK_DIR=${TASK_DIR:-$REPO/tasks/joint4_paired_20261129}
ROOT=${ROOT:-$REPO/outputs/bal_joint4_20261129}
LOG=${LOG:-$REPO/outputs/logs/bal_joint4_20261129}

log() { echo "[$(date '+%F %T')] $*"; }

while true; do
  if [ -f "$ROOT/QUEUE_DONE" ]; then
    log "phase1 QUEUE_DONE found; starting phase2 (HH/LL + all-8 analyses)"
    exec bash "$TASK_DIR/run_train_eval_all8_phase2.sh" \
      >> "$LOG/queue_phase2.log" 2>&1
  fi
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]|preflight failed" \
       "$LOG/queue.log" 2>/dev/null; then
    log "phase1 FAILED marker found; phase2 NOT started"
    exit 1
  fi
  sleep 60
done
