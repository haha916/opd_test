#!/bin/bash
# Auto-shutdown after the round-3 LH random-control queue completes
# *successfully* (2026-12-03).
#
# Waits for outputs/mixed_loss_3arm_20261202/QUEUE_DONE_LH_RAND_ALL, then
# verifies:
#   - 3 training checkpoints (lh_rand_s1/s2/s3 step_0200)
#   - 5 per-arm eval files per new arm in eval/per_arm
#   - merged 9-arm eval outputs + analysis REPORT_zh.md
#   - 6 teacher-LL strata reports (lh_rand_sX vs lh_rule / lh_rule_rev)
#   - downstream all_summary.json for the 3 new arms + regenerated
#     summary.csv / SUMMARY_zh.md
#   - per-problem report regenerated (8 arms)
#   - no failure marker in the queue log
# Only then calls /usr/bin/shutdown -h now.  On failure/timeout it exits
# WITHOUT shutting the machine down.
#
# Env:
#   DRY_RUN=1     log instead of shutting down
#   CHECK_ONLY=1  evaluate the current state and exit
#   MAX_WAIT=...  seconds to wait for QUEUE_DONE (default 12 h)
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
DOWN=${DOWN:-$REPO/outputs/downstream_eval_20261203}
LOG=${LOG:-$REPO/outputs/logs/lh_rand_ctrl_20261203/auto_shutdown.log}
QLOG=${QLOG:-$REPO/outputs/logs/lh_rand_ctrl_20261203/queue_stdout.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ARMS=(lh_rand_s1 lh_rand_s2 lh_rand_s3)
BENCHES=(aime24 aime25 amc23)
MAX_WAIT=${MAX_WAIT:-43200}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ] \
    || { log "MISSING: $ROOT/QUEUE_DONE_LH_RAND_ALL"; miss=1; }
  for a in "${ARMS[@]}"; do
    if ! ls "$ROOT/$a/train/step_0200/model.safetensors" >/dev/null 2>&1 \
       && ! ls "$ROOT/$a/train/step_0200/pytorch_model.bin" >/dev/null 2>&1; then
      log "MISSING: checkpoint $a"; miss=1
    fi
    for f in pool holdout_pos teacher_pos; do
      [ -s "$ROOT/eval/per_arm/${f}_${a}.npz" ] \
        || { log "MISSING: eval/per_arm/${f}_${a}.npz"; miss=1; }
    done
    for f in holdout teacher_eval; do
      [ -s "$ROOT/eval/per_arm/${f}_${a}.json" ] \
        || { log "MISSING: eval/per_arm/${f}_${a}.json"; miss=1; }
    done
    [ -s "$DOWN/$a/all_summary.json" ] \
      || { log "MISSING: downstream $a/all_summary.json"; miss=1; }
    for b in "${BENCHES[@]}"; do
      [ -s "$DOWN/$a/${b}_summary.json" ] \
        || { log "MISSING: downstream $a/${b}_summary.json"; miss=1; }
    done
  done
  [ -s "$ROOT/eval/pool_position_kl.npz" ] \
    || { log "MISSING: merged pool_position_kl.npz"; miss=1; }
  [ -s "$ROOT/analysis/REPORT_zh.md" ] \
    || { log "MISSING: analysis/REPORT_zh.md"; miss=1; }
  for a in "${ARMS[@]}"; do
    for b in lh_rule lh_rule_rev; do
      [ -s "$ROOT/ll_strata_${a}_${b}/REPORT_zh.md" ] \
        || { log "MISSING: ll_strata_${a}_${b}/REPORT_zh.md"; miss=1; }
    done
  done
  [ -s "$DOWN/summary.csv" ] || { log "MISSING: downstream summary.csv"; miss=1; }
  [ -s "$DOWN/SUMMARY_zh.md" ] || { log "MISSING: downstream SUMMARY_zh.md"; miss=1; }
  [ -s "$DOWN/per_problem/REPORT_zh.md" ] \
    || { log "MISSING: per_problem/REPORT_zh.md"; miss=1; }
  if grep -qE "TRAIN FAILED|EVAL FAILED|DOWNSTREAM FAILED|MISSING model" \
      "$QLOG" 2>/dev/null; then
    log "failure marker found in $QLOG"; miss=1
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
  if [ -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ]; then break; fi
  if pgrep -f "run_lh_rand.sh" >/dev/null; then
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

log "QUEUE_DONE_LH_RAND_ALL seen; waiting 60s for the queue to exit"
sleep 60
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
