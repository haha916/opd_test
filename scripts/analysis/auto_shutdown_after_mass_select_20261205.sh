#!/bin/bash
# Auto-shutdown after the mass-select queue completes successfully.
# Waits for outputs/mass_select_20261205/QUEUE_DONE, then verifies:
#   - no QUEUE_FAIL marker
#   - 4 arm checkpoints (step_0200/model.safetensors)
#   - all per-arm eval files (pool / holdout / holdout_pos / teacher / teacher_pos)
#   - merged eval outputs (pool/holdout/teacher position npz + summaries)
#   - no failure markers in the queue log
# Best-effort: runs the dedicated analyzer if present (failure logged,
# does NOT block shutdown -- eval npz files are the expensive artifacts and
# the analysis is CPU-only and re-runnable offline).
# Only then calls /usr/bin/shutdown -h now.  On gate failure/timeout it
# exits WITHOUT shutting down.
#
# Env: DRY_RUN=1 | CHECK_ONLY=1 | MAX_WAIT=86400
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
ROOT=${ROOT:-$REPO/outputs/mass_select_20261205}
LOG=${LOG:-$REPO/outputs/logs/mass_select_20261205/auto_shutdown.log}
QLOG=${QLOG:-$REPO/outputs/logs/mass_select_20261205_queue.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ARMS=(mass_hi_rkl mass_hi_fkl mass_lo_fkl mass_lo_rkl)
ANALYZE=$REPO/scripts/analysis/analyze_mass_select_20261205.py
MAX_WAIT=${MAX_WAIT:-86400}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$ROOT/QUEUE_DONE" ] || { log "MISSING: $ROOT/QUEUE_DONE"; miss=1; }
  if [ -e "$ROOT/QUEUE_FAIL" ]; then log "FAIL marker present"; miss=1; fi
  for f in \
    "$ROOT/eval/pool_position_kl.npz" \
    "$ROOT/eval/holdout_repl64.json" \
    "$ROOT/eval/holdout_position_kl.npz" \
    "$ROOT/eval/teacher_eval_kl.json" \
    "$ROOT/eval/teacher_position_kl.npz" ; do
    [ -s "$f" ] || { log "MISSING: $f"; miss=1; }
  done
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
  if grep -qE "TRAIN FAILED|EVAL FAILED|MERGE rc=[1-9]|preflight failed|no GPU" \
       "$QLOG" 2>/dev/null; then
    log "failure marker found in $QLOG"
    miss=1
  fi
  "$PY" - "$ROOT" "${ARMS[@]}" <<'PYEOF' || miss=1
import sys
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
  if [ -e "$ROOT/QUEUE_DONE" ]; then break; fi
  if pgrep -f "tasks/mass_select_20261205/run_train_eval.sh" >/dev/null; then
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
if [ -f "$ANALYZE" ]; then
  log "running dedicated analyzer (best-effort)"
  "$PY" -I "$ANALYZE" > "$LOG.analyze.log" 2>&1
  rc=$?
  log "analyzer rc=$rc (non-blocking)"
else
  log "analyzer not present; skipping (non-blocking)"
fi

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1: would shut down now"
  exit 0
fi
sync
log "calling /usr/bin/shutdown -h now"
/usr/bin/shutdown -h now || { log "shutdown command failed"; exit 5; }
