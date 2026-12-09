#!/bin/bash
# Chain: wait for the round-3 LH random control to finish
# (QUEUE_DONE_LH_RAND_ALL), then launch the round-4 sum-loss arm.
# No auto-shutdown anywhere (user 2026-12-03).
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)
ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
LOG=${LOG:-$REPO/outputs/logs/sum_rkl_fkl_20261203}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
MAX_WAIT=${MAX_WAIT:-43200}

mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*" ; }

log "chain started: waiting for $ROOT/QUEUE_DONE_LH_RAND_ALL (max ${MAX_WAIT}s)"
start=$(date +%s)
while [ ! -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ]; do
  now=$(date +%s)
  if [ $((now - start)) -ge "$MAX_WAIT" ]; then
    log "timeout after ${MAX_WAIT}s waiting for round 3; NOT starting round 4"
    exit 2
  fi
  if ! pgrep -f "run_lh_rand.sh" >/dev/null; then
    # queue process gone; give the flag 5 more minutes to appear, else abort
    if [ ! -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ]; then
      sleep 300
      if [ ! -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ]; then
        log "round-3 queue died without QUEUE_DONE_LH_RAND_ALL; NOT starting round 4"
        exit 3
      fi
    fi
  fi
  sleep 120
done

log "QUEUE_DONE_LH_RAND_ALL seen; launching round 4"
"$PY" --version
PY="$PY" bash "$SCRIPT_DIR/run_sum_rkl_fkl.sh" 2>&1 | tee -a "$LOG/queue_stdout.log"
rc=${PIPESTATUS[0]}
log "round 4 finished rc=$rc"
exit "$rc"
