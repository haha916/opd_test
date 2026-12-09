#!/bin/bash
# Auto-shutdown after the 2026-12-03 downstream generation eval completes
# *successfully*.
#
# Waits for outputs/downstream_eval_20261203/DOWNSTREAM_DONE, then verifies:
#   - all 5 arms have all_summary.json and per-bench summaries
#     (aime24 / aime25 / amc23)
#   - summary.csv and SUMMARY_zh.md exist
#   - no "EVAL FAILED" marker in the queue log
# Only then calls /usr/bin/shutdown -h now.  On failure/timeout it exits
# without shutting the machine down.
#
# Env:
#   DRY_RUN=1     log instead of shutting down
#   CHECK_ONLY=1  evaluate the current state and exit
#   MAX_WAIT=...  seconds to wait for DOWNSTREAM_DONE (default 6 h)
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
OUT=${OUT:-$REPO/outputs/downstream_eval_20261203}
LOG=${LOG:-$REPO/outputs/logs/downstream_eval_20261203/auto_shutdown.log}
QLOG=${QLOG:-$REPO/outputs/logs/downstream_eval_20261203/queue_stdout.log}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ARMS=(base reverse double_fkl lh_rule lh_rule_rev)
BENCHES=(aime24 aime25 amc23)
MAX_WAIT=${MAX_WAIT:-21600}
DRY_RUN=${DRY_RUN:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

check_done() {
  local miss=0
  [ -e "$OUT/DOWNSTREAM_DONE" ] || { log "MISSING: $OUT/DOWNSTREAM_DONE"; miss=1; }
  [ -s "$OUT/summary.csv" ] || { log "MISSING: $OUT/summary.csv"; miss=1; }
  [ -s "$OUT/SUMMARY_zh.md" ] || { log "MISSING: $OUT/SUMMARY_zh.md"; miss=1; }
  for a in "${ARMS[@]}"; do
    [ -s "$OUT/$a/all_summary.json" ] \
      || { log "MISSING: $OUT/$a/all_summary.json"; miss=1; }
    for b in "${BENCHES[@]}"; do
      [ -s "$OUT/$a/${b}_summary.json" ] \
        || { log "MISSING: $OUT/$a/${b}_summary.json"; miss=1; }
    done
  done
  if grep -qE "EVAL FAILED|MISSING model" "$QLOG" 2>/dev/null; then
    log "failure marker found in $QLOG"
    miss=1
  fi
  # every all_summary.json must have a finite macro accuracy and non-zero questions
  "$PY" - "$OUT" "${ARMS[@]}" <<'PYEOF' || miss=1
import json, math, sys
from pathlib import Path
out, arms = Path(sys.argv[1]), sys.argv[2:]
bad = 0
for a in arms:
    p = out / a / "all_summary.json"
    if not p.exists():
        continue
    try:
        d = json.load(open(p))
        acc = d["macro_acc_mean"]
        if not isinstance(acc, (int, float)) or not math.isfinite(acc):
            print(f"PYCHECK bad macro_acc for {a}: {acc}")
            bad = 1
        for b, m in d.get("per_bench", {}).items():
            x = m.get("acc_mean")
            if not isinstance(x, (int, float)) or not math.isfinite(x):
                print(f"PYCHECK bad per-bench acc for {a}/{b}: {x}")
                bad = 1
    except Exception as exc:  # noqa: BLE001
        print(f"PYCHECK FAIL {a}: {exc}")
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
  if [ -e "$OUT/DOWNSTREAM_DONE" ]; then break; fi
  if pgrep -f "run_downstream_eval.sh" >/dev/null; then
    gone=0
  else
    gone=$((gone + 1))
    if [ "$gone" -ge 5 ]; then
      log "downstream eval process gone for 10 min without DOWNSTREAM_DONE; NOT shutting down"
      exit 3
    fi
  fi
  now=$(date +%s)
  if [ $((now - start)) -ge "$MAX_WAIT" ]; then
    log "timeout after ${MAX_WAIT}s without DOWNSTREAM_DONE; NOT shutting down"
    exit 2
  fi
  sleep 120
done

log "DOWNSTREAM_DONE seen; waiting 60s for the queue to exit"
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
