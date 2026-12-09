#!/bin/bash
# Auto-shutdown after the dyn_mixed queue completes successfully.
# Waits for outputs/dynmixed_20261208/QUEUE_DONE, then verifies:
#   - no QUEUE_FAIL marker
#   - step_0200/model.safetensors
#   - all per-arm eval files (pool / holdout json / holdout_pos /
#     teacher_eval json / teacher_pos)
#   - merged eval outputs (pool/holdout/teacher position npz)
#   - no failure markers in the queue log
# Analysis is best-effort (CPU, re-runnable) and does NOT block shutdown.
# Only then calls /usr/bin/shutdown -h now; on failure/timeout it exits
# WITHOUT shutting down.
#
# Env: DRY_RUN=1 | CHECK_ONLY=1 | MAX_WAIT=86400
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
ROOT=${ROOT:-$REPO/outputs/dynmixed_20261208}
LOG=${LOG:-$REPO/outputs/logs/dynmixed_20261208/auto_shutdown.log}
QLOG=${QLOG:-$REPO/outputs/logs/dynmixed_20261208/train.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ARMS=(dynmixed dynmixed_rev)
MAX_WAIT=${MAX_WAIT:-43200}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE" ] || { log "MISSING: $ROOT/QUEUE_DONE"; miss=1; }
  if [ -e "$ROOT/QUEUE_FAIL" ]; then log "FAIL marker present"; miss=1; fi
  for a in "${ARMS[@]}"; do
    [ -s "$ROOT/$a/train/step_0200/model.safetensors" ] \
      || { log "MISSING: $a/train/step_0200/model.safetensors"; miss=1; }
    for f in \
      "$ROOT/eval/per_arm/pool_${a}.npz" \
      "$ROOT/eval/per_arm/holdout_${a}.json" \
      "$ROOT/eval/per_arm/holdout_pos_${a}.npz" \
      "$ROOT/eval/per_arm/teacher_eval_${a}.json" \
      "$ROOT/eval/per_arm/teacher_pos_${a}.npz" ; do
      [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
    done
  done
  for f in \
    "$ROOT/eval/pool_position_kl.npz" \
    "$ROOT/eval/holdout_position_kl.npz" \
    "$ROOT/eval/teacher_position_kl.npz" ; do
    [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
  done
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]|preflight failed|no GPU|Traceback" \
       "$(dirname "$LOG")"/*.log 2>/dev/null; then
    log "failure marker found in $(dirname "$LOG")/*.log"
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
  if pgrep -f "tasks/dynmixed_20261208/run_train_eval.sh" >/dev/null; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge 5 ]; then
      log "queue process gone for 10 min without QUEUE_DONE; NOT shutting down"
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

log "QUEUE_DONE seen; waiting 120s for the queue to exit"
sleep 120
if ! check_done; then
  log "completion check FAILED; NOT shutting down"
  exit 4
fi

log "all completion checks passed"
if [ -f "$REPO/scripts/analysis/analyze_dynmixed_20261208.py" ]; then
  log "re-running analyzer (best-effort)"
  "$PY" -I "$REPO/scripts/analysis/analyze_dynmixed_20261208.py" \
    --root "$ROOT" > "$LOG.analyze.log" 2>&1
  log "analyzer rc=$? (non-blocking)"
fi

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1: would shut down now"
  exit 0
fi
sync
log "calling /usr/bin/shutdown -h now"
/usr/bin/shutdown -h now || { log "shutdown command failed"; exit 5; }
