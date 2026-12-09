#!/bin/bash
# Wait for the bb3600 RKL+FKL queue to finish, then shut the instance down.
# The AutoDL /usr/bin/shutdown wrapper stops supervisord, which ends the
# container.  This watcher is intentionally separate from the training queue.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
CMP=$REPO/outputs/bb3600_compare_rklfkl_20261126
LOG=$REPO/outputs/logs/bb3600_rklfkl_lr3e6_20261126
QPID=${QPID:-28850}
OUT=$LOG/auto_shutdown.log
mkdir -p "$LOG"

log() { echo "[$(date '+%F %T')] $*" >> "$OUT"; }

log "watcher started; queue pid=$QPID"
deadline=$(( $(date +%s) + 6*3600 ))

while kill -0 "$QPID" 2>/dev/null; do
  cmd=$(ps -p "$QPID" -o args= 2>/dev/null || true)
  case "$cmd" in
    *run_bb3600_rklfkl_lr3e6_20261126.sh*) ;;
    *) log "queue pid no longer matches the expected command; stop waiting"; break ;;
  esac
  now=$(date +%s)
  if [ "$now" -gt "$deadline" ]; then
    log "6h timeout while queue still running; shutting down anyway"
    break
  fi
  sleep 30
done

# If the queue wrapper died but the training child is still alive, wait for it.
while pgrep -f "train_fixed_pool_position_mask_loss.py.*bb3600_rklfkl_lr3e6_20261126/train" >/dev/null 2>&1; do
  now=$(date +%s)
  if [ "$now" -gt "$deadline" ]; then
    log "6h timeout while training child still running"
    break
  fi
  sleep 30
done

# Give the queue a short grace period to write QUEUE_DONE / final logs.
for _ in $(seq 1 6); do
  [ -f "$CMP/QUEUE_DONE" ] && break
  sleep 30
done

{
  log "queue finished; status:"
  if [ -f "$CMP/QUEUE_DONE" ]; then
    log "  QUEUE_DONE present"
  else
    log "  QUEUE_DONE missing (run may have failed)"
  fi
  tail -20 "$LOG/queue.log" 2>/dev/null || true
  ls -lh "$CMP" 2>/dev/null || true
  ls -lh "$CMP/eval" 2>/dev/null || true
} >> "$OUT" 2>&1

sync
sleep 10
log "calling shutdown"
shutdown >> "$OUT" 2>&1 || true

# Fallback only if the wrapper returned instead of stopping the instance.
sleep 30
log "shutdown returned; trying poweroff as fallback"
poweroff >> "$OUT" 2>&1 || true
