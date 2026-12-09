#!/bin/bash
# Auto-shutdown after the balanced-quadrant queue completes *successfully*.
#
# Waits for outputs/bal_quad_20261128/QUEUE_DONE, then verifies that every
# expected artifact exists and that queue.log has no failure markers.  Only
# then calls /usr/bin/shutdown -h now.  On failure/timeout it exits without
# shutting the machine down.
#
# Env:
#   DRY_RUN=1     log instead of shutting down
#   CHECK_ONLY=1  evaluate the current state and exit
#   MAX_WAIT=...  seconds to wait for QUEUE_DONE (default 86400 = 24 h)
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
ROOT=$REPO/outputs/bal_quad_20261128
LOG=$REPO/outputs/logs/bal_quad_20261128/auto_shutdown.log
QLOG=$REPO/outputs/logs/bal_quad_20261128/queue.log
ARMS=(hh_rkl hh_fkl hl_rkl hl_fkl lh_rkl lh_fkl ll_rkl ll_fkl)
MAX_WAIT=${MAX_WAIT:-86400}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE" ] || { log "MISSING: $ROOT/QUEUE_DONE"; miss=1; }
  for f in \
    "$ROOT/eval/pool_position_kl.npz" \
    "$ROOT/eval/holdout_repl64.json" \
    "$ROOT/eval/holdout_position_kl.npz" \
    "$ROOT/eval/teacher_eval_kl.json" \
    "$ROOT/eval/teacher_position_kl.npz" \
    "$ROOT/eval/teacher_eval_summary.md" \
    "$ROOT/heldout_stratified/SUMMARY_zh.md" ; do
    [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
  done
  for a in "${ARMS[@]}"; do
    for f in \
      "$ROOT/eval/per_arm/pool_${a}.npz" \
      "$ROOT/eval/per_arm/holdout_${a}.json" \
      "$ROOT/eval/per_arm/holdout_pos_${a}.npz" \
      "$ROOT/eval/per_arm/teacher_eval_${a}.json" \
      "$ROOT/eval/per_arm/teacher_pos_${a}.npz" \
      "$ROOT/teacher_quadrant/${a}/REPORT_zh.md" ; do
      [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
    done
  done
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]" "$QLOG" 2>/dev/null; then
    log "failure marker found in $QLOG"
    miss=1
  fi
  return "$miss"
}

if [ "$CHECK_ONLY" = "1" ]; then
  if check_done; then log "CHECK: complete"; exit 0
  else log "CHECK: not complete"; exit 1; fi
fi

log "auto-shutdown watcher started (max_wait=${MAX_WAIT}s dry_run=${DRY_RUN})"
start=$(date +%s)
gone=0
while :; do
  if [ -e "$ROOT/QUEUE_DONE" ]; then break; fi
  if pgrep -f "bash tasks/balanced_quadrants_20261128/run_train_eval.sh" >/dev/null; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge 5 ]; then
      log "queue process gone for 5 min without QUEUE_DONE; NOT shutting down"
      exit 3
    fi
  fi
  now=$(date +%s)
  if [ $((now - start)) -ge "$MAX_WAIT" ]; then
    log "timeout after ${MAX_WAIT}s without QUEUE_DONE; NOT shutting down"
    exit 2
  fi
  sleep 120
done

log "QUEUE_DONE seen; waiting 60s for the queue to exit"
sleep 120
if ! check_done; then
  log "completion check FAILED; NOT shutting down"
  exit 4
fi

log "all completion checks passed"
if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1: would shut down now"
  exit 0
fi
sync
log "calling /usr/bin/shutdown -h now"
/usr/bin/shutdown -h now || { log "shutdown command failed"; exit 5; }
