#!/bin/bash
# Watch the zeroconf ext chain (queue -> dynamics -> probes -> compare);
# shut down ONLY after the full chain succeeds.  User request 2026-12-06
# ("完成后，自动关机", supersedes the earlier no-shutdown instruction).
# Gate = QUEUE_DONE_EXT + no FAIL marker + dynamics REPORT + both probe
# positions.csv + transitions REPORT + both 600-step finals + 24 ext eval
# files.  On gate failure: log loudly, do NOT shut down.
# Env: DRY_RUN=1 | MAX_WAIT=86400
set -u
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
ROOT=$REPO/outputs/zeroconf_20261206
OUT=$REPO/outputs/conflict_creation_20261206
LOG=$REPO/outputs/logs/zeroconf_20261206
PY=/root/miniconda3/envs/verl_opd/bin/python
MAX_WAIT=${MAX_WAIT:-86400}
DRY_RUN=${DRY_RUN:-0}
note() { echo "[$(date '+%F %T')] $*" >> "$LOG/ext_watch.log"; }

note "shutdown watcher v2 started (max_wait=${MAX_WAIT}s dry_run=${DRY_RUN})"
start=$(date +%s)
while :; do
  [ -e "$ROOT/QUEUE_DONE_EXT" ] && break
  [ -e "$ROOT/QUEUE_FAIL_EXT" ] && { note "QUEUE_FAIL_EXT seen; chain failed, NOT shutting down"; exit 3; }
  [ $(( $(date +%s) - start )) -ge "$MAX_WAIT" ] && { note "timeout; NOT shutting down"; exit 2; }
  sleep 300
done
note "QUEUE_DONE_EXT seen; running chain"
"$PY" -I "$REPO/scripts/analysis/analyze_zc_ext_dynamics.py" >> "$LOG/ext_watch.log" 2>&1
note "dynamics rc=$?"
bash "$REPO/tasks/zeroconf_20261206/run_conflict_creation_probe_20261206.sh" >> "$LOG/probe_creation.log" 2>&1
note "probes rc=$?"
"$PY" -I "$REPO/scripts/analysis/compare_conflict_creation_20261206.py" >> "$LOG/ext_watch.log" 2>&1
note "compare rc=$?"

miss=0
[ -s "$ROOT/ext_dynamics/REPORT_zh.md" ] || { note "GATE MISSING dynamics REPORT"; miss=1; }
[ -s "$OUT/transitions.csv" ] || { note "GATE MISSING transitions.csv"; miss=1; }
[ -s "$OUT/REPORT_zh.md" ] || { note "GATE MISSING creation REPORT"; miss=1; }
for arm in zeroconf_rkl zeroconf_fkl; do
  [ -s "$ROOT/$arm/train_ext/run1/step_0600/model.safetensors" ] || { note "GATE MISSING $arm final weights"; miss=1; }
  [ -s "$OUT/$arm/positions.csv" ] || { note "GATE MISSING $arm probe positions.csv"; miss=1; }
done
n_ext=$(ls "$ROOT/eval/ext/" 2>/dev/null | grep -c "\.npz$")
[ "$n_ext" -eq 24 ] || { note "GATE ext eval npz count=$n_ext (expect 24)"; miss=1; }
[ "$miss" -eq 0 ] || { note "gate FAILED; machine stays up for inspection"; exit 4; }

note "all gates passed"
if [ "$DRY_RUN" = "1" ]; then note "DRY_RUN=1: would shut down now"; exit 0; fi
sync
note "calling /usr/bin/shutdown -h now"
/usr/bin/shutdown -h now || { note "shutdown command failed"; exit 5; }
