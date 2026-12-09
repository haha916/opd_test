#!/bin/bash
# Auto-shutdown after BOTH round-3 (lh_rand) and round-4 (sum_rkl_fkl)
# complete *successfully* (user request 2026-12-04 00:54).
#
# Waits for QUEUE_DONE_SUM_RF (round 4 is chained after round 3, so this
# implies QUEUE_DONE_LH_RAND_ALL too, but both are checked), then verifies:
#   round 3: 3 checkpoints, per-arm evals, merged evals, analysis REPORT,
#            6 ll_strata reports, 3 downstream summaries, per_problem report
#   round 4: sum_rkl_fkl checkpoint, 5 per-arm evals, 3 ll_strata reports,
#            downstream summary, regenerated per_problem report
#   no failure markers in either queue log; no queue processes left
# Only then calls /usr/bin/shutdown -h now.  On failure/timeout it exits
# WITHOUT shutting the machine down.
#
# Env: DRY_RUN=1 (log only) / CHECK_ONLY=1 / MAX_WAIT=... (default 8 h from
# watcher start; round 4 expected to finish ~06:00).
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
DOWN=${DOWN:-$REPO/outputs/downstream_eval_20261203}
LOG=${LOG:-$REPO/outputs/logs/sum_rkl_fkl_20261203/auto_shutdown.log}
QLOG3=${QLOG3:-$REPO/outputs/logs/lh_rand_ctrl_20261203/queue_stdout.log}
QLOG4=${QLOG4:-$REPO/outputs/logs/sum_rkl_fkl_20261203/queue_stdout.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
R3=(lh_rand_s1 lh_rand_s2 lh_rand_s3)
R4=(sum_rkl_fkl)
BENCHES=(aime24 aime25 amc23)
MAX_WAIT=${MAX_WAIT:-28800}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

ck_ckpt() {  # $1 = arm dir under ROOT
  ls "$ROOT/$1/train/step_0200/model.safetensors" >/dev/null 2>&1 \
    || ls "$ROOT/$1/train/step_0200/pytorch_model.bin" >/dev/null 2>&1 \
    || { log "MISSING: checkpoint $1"; return 1; }
}

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE_LH_RAND_ALL" ] \
    || { log "MISSING: QUEUE_DONE_LH_RAND_ALL"; miss=1; }
  [ -e "$ROOT/QUEUE_DONE_SUM_RF" ] \
    || { log "MISSING: QUEUE_DONE_SUM_RF"; miss=1; }

  for a in "${R3[@]}" "${R4[@]}"; do
    ck_ckpt "$a" || miss=1
    for f in pool holdout_pos teacher_pos; do
      [ -s "$ROOT/eval/per_arm/${f}_${a}.npz" ] \
        || { log "MISSING: eval/per_arm/${f}_${a}.npz"; miss=1; }
    done
    for f in holdout teacher_eval; do
      [ -s "$ROOT/eval/per_arm/${f}_${a}.json" ] \
        || { log "MISSING: eval/per_arm/${f}_${a}.json"; miss=1; }
    done
  done

  [ -s "$ROOT/analysis/REPORT_zh.md" ] \
    || { log "MISSING: analysis/REPORT_zh.md"; miss=1; }
  for a in "${R3[@]}"; do
    for b in lh_rule lh_rule_rev; do
      [ -s "$ROOT/ll_strata_${a}_${b}/REPORT_zh.md" ] \
        || { log "MISSING: ll_strata_${a}_${b}/REPORT_zh.md"; miss=1; }
    done
  done
  for b in double_fkl reverse lh_rule; do
    [ -s "$ROOT/ll_strata_sum_rkl_fkl_${b}/REPORT_zh.md" ] \
      || { log "MISSING: ll_strata_sum_rkl_fkl_${b}/REPORT_zh.md"; miss=1; }
  done

  for a in "${R3[@]}" "${R4[@]}"; do
    [ -s "$DOWN/$a/all_summary.json" ] \
      || { log "MISSING: downstream $a/all_summary.json"; miss=1; }
    for b in "${BENCHES[@]}"; do
      [ -s "$DOWN/$a/${b}_summary.json" ] \
        || { log "MISSING: downstream $a/${b}_summary.json"; miss=1; }
    done
  done
  [ -s "$DOWN/summary.csv" ] || { log "MISSING: summary.csv"; miss=1; }
  [ -s "$DOWN/SUMMARY_zh.md" ] || { log "MISSING: SUMMARY_zh.md"; miss=1; }
  [ -s "$DOWN/per_problem/REPORT_zh.md" ] \
    || { log "MISSING: per_problem/REPORT_zh.md"; miss=1; }

  for q in "$QLOG3" "$QLOG4"; do
    if grep -qE "TRAIN FAILED|EVAL FAILED|DOWNSTREAM FAILED|MISSING model|DISK GUARD" \
        "$q" 2>/dev/null; then
      log "failure marker in $q"; miss=1
    fi
  done

  # summary.csv must include all 9 evaluated arms
  for a in base reverse double_fkl lh_rule lh_rule_rev \
           lh_rand_s1 lh_rand_s2 lh_rand_s3 sum_rkl_fkl; do
    grep -q "^$a," "$DOWN/summary.csv" 2>/dev/null \
      || { log "MISSING arm row in summary.csv: $a"; miss=1; }
  done

  return "$miss"
}

if [ "$CHECK_ONLY" = "1" ]; then
  if check_done; then log "CHECK: complete"; exit 0
  else log "CHECK: not complete"; exit 1; fi
fi

log "auto-shutdown watcher started (max_wait=${MAX_WAIT}s dry_run=${DRY_RUN})"
start=$(date +%s)
while :; do
  if [ -e "$ROOT/QUEUE_DONE_SUM_RF" ]; then break; fi
  now=$(date +%s)
  if [ $((now - start)) -ge "$MAX_WAIT" ]; then
    log "timeout after ${MAX_WAIT}s without QUEUE_DONE_SUM_RF; NOT shutting down"
    exit 2
  fi
  sleep 120
done

log "QUEUE_DONE_SUM_RF seen; waiting 90s for queues to exit"
sleep 90
if pgrep -f "run_lh_rand.sh|run_sum_rkl_fkl.sh|run_after_lh_rand.sh" >/dev/null; then
  log "queue processes still alive; NOT shutting down"
  exit 3
fi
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
