#!/bin/bash
# Auto-shutdown after the joint4 paired queue completes *successfully*.
#
# Waits for outputs/bal_joint4_20261129/QUEUE_DONE_ALL8, then verifies:
#   - 8 arm checkpoints (step_0200/model.safetensors)
#   - all per-arm eval files (pool / holdout / holdout_pos / teacher / teacher_pos)
#   - merged 4-grid eval outputs with all 8 arm columns
#   - heldout_stratified (global + per-arm)
#   - teacher_quadrant/<arm> reports for 8 arms
#   - paired_analysis report/CSVs/per-position npz for 4 pairs
#   - no failure markers in queue.log / queue_phase2.log
# Only then calls /usr/bin/shutdown -h now.  On failure/timeout it exits
# without shutting the machine down.
#
# Env:
#   DRY_RUN=1     log instead of shutting down
#   CHECK_ONLY=1  evaluate the current state and exit
#   MAX_WAIT=...  seconds to wait for QUEUE_DONE_ALL8 (default 86400 = 24 h)
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
ROOT=${ROOT:-$REPO/outputs/bal_joint4_20261129}
LOG=${LOG:-$REPO/outputs/logs/bal_joint4_20261129/auto_shutdown.log}
QLOG1=${QLOG1:-$REPO/outputs/logs/bal_joint4_20261129/queue.log}
QLOG2=${QLOG2:-$REPO/outputs/logs/bal_joint4_20261129/queue_phase2.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ARMS=(hh_rkl hh_fkl hl_rkl hl_fkl lh_rkl lh_fkl ll_rkl ll_fkl)
MAX_WAIT=${MAX_WAIT:-86400}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE_ALL8" ] || { log "MISSING: $ROOT/QUEUE_DONE_ALL8"; miss=1; }
  for f in \
    "$ROOT/eval/pool_position_kl.npz" \
    "$ROOT/eval/holdout_repl64.json" \
    "$ROOT/eval/holdout_position_kl.npz" \
    "$ROOT/eval/teacher_eval_kl.json" \
    "$ROOT/eval/teacher_position_kl.npz" \
    "$ROOT/eval/teacher_eval_summary.md" \
    "$ROOT/eval/holdout_summary.md" \
    "$ROOT/heldout_stratified/SUMMARY_zh.md" \
    "$ROOT/paired_analysis/REPORT_zh.md" \
    "$ROOT/paired_analysis/summary.json" \
    "$ROOT/paired_analysis/paired_overall.csv" \
    "$ROOT/paired_analysis/paired_by_base_kl_quintile.csv" \
    "$ROOT/paired_analysis/ancova.csv" ; do
    [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
  done
  for pair in HH HL LH LL; do
    [ -s "$ROOT/paired_analysis/heldout_per_position_${pair}-paired.npz" ] \
      || { log "MISSING: heldout_per_position_${pair}-paired.npz"; miss=1; }
  done
  for a in "${ARMS[@]}"; do
    [ -s "$ROOT/$a/train/step_0200/model.safetensors" ] \
      || { log "MISSING: $a/train/step_0200/model.safetensors"; miss=1; }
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
  # NOTE: heldout_stratified dirs are named by config arm labels (HL-RKL etc.)
  for lab in HH-RKL HH-FKL HL-RKL HL-FKL LH-RKL LH-FKL LL-RKL LL-FKL; do
    [ -s "$ROOT/heldout_stratified/$lab/summary.json" ] \
      || { log "MISSING: heldout_stratified/$lab/summary.json"; miss=1; }
  done
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]|preflight failed|ANALYZE.*rc=[1-9]" \
       "$QLOG1" 2>/dev/null; then
    log "failure marker found in $QLOG1"
    miss=1
  fi
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]|preflight failed|ANALYZE.*rc=[1-9]" \
       "$QLOG2" 2>/dev/null; then
    log "failure marker found in $QLOG2"
    miss=1
  fi
  # merged npz must contain all 8 arm columns; paired summary must have 4 pairs
  "$PY" - "$ROOT" "${ARMS[@]}" <<'PYEOF' || miss=1
import json, sys
import numpy as np
root, arms = sys.argv[1], sys.argv[2:]
bad = 0
for name in ("pool_position_kl.npz", "holdout_position_kl.npz",
             "teacher_position_kl.npz"):
    path = f"{root}/eval/{name}"
    try:
        with np.load(path) as d:
            keys = set(d.files)
    except Exception as exc:  # noqa: BLE001
        print(f"PYCHECK FAIL {path}: {exc}")
        bad = 1
        continue
    for a in arms:
        for pref in ("rkl_", "fkl_"):
            if pref + a not in keys:
                print(f"PYCHECK MISSING {name}: {pref}{a}")
                bad = 1
try:
    s = json.load(open(f"{root}/paired_analysis/summary.json"))
    pairs = {p["pair"] for p in s.get("pairs", [])}
    need = {"HH-paired", "HL-paired", "LH-paired", "LL-paired"}
    if not need <= pairs:
        print(f"PYCHECK paired summary missing {sorted(need - pairs)}")
        bad = 1
except Exception as exc:  # noqa: BLE001
    print(f"PYCHECK FAIL paired summary: {exc}")
    bad = 1
sys.exit(bad)
PYEOF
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
  if [ -e "$ROOT/QUEUE_DONE_ALL8" ]; then break; fi
  if pgrep -f "run_train_eval_all8_phase2.sh" >/dev/null; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge 5 ]; then
      log "phase2 queue process gone for 10 min without QUEUE_DONE_ALL8; NOT shutting down"
      exit 3
    fi
  fi
  now=$(date +%s)
  if [ $((now - start)) -ge "$MAX_WAIT" ]; then
    log "timeout after ${MAX_WAIT}s without QUEUE_DONE_ALL8; NOT shutting down"
    exit 2
  fi
  sleep 120
done

log "QUEUE_DONE_ALL8 seen; waiting 120s for the queue to exit"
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
