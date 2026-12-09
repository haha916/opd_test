#!/bin/bash
# Full chain watcher (v2): wait for the ext queue, then dynamics analyzer,
# then conflict-creation probes, then comparison.  NO shutdown.
set -u
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
ROOT=$REPO/outputs/zeroconf_20261206
LOG=$REPO/outputs/logs/zeroconf_20261206
PY=/root/miniconda3/envs/verl_opd/bin/python
note() { echo "[$(date '+%F %T')] $*" >> "$LOG/ext_watch.log"; }
while :; do
  [ -e "$ROOT/QUEUE_DONE_EXT" ] && break
  [ -e "$ROOT/QUEUE_FAIL_EXT" ] && { note "QUEUE_FAIL_EXT seen; chain stops (no analysis)"; exit 3; }
  sleep 300
done
note "QUEUE_DONE_EXT seen; running dynamics analyzer"
"$PY" -I "$REPO/scripts/analysis/analyze_zc_ext_dynamics.py" >> "$LOG/ext_watch.log" 2>&1
note "dynamics rc=$?"
note "running conflict-creation probes (GPU now free)"
bash "$REPO/tasks/zeroconf_20261206/run_conflict_creation_probe_20261206.sh" >> "$LOG/probe_creation.log" 2>&1
note "probes rc=$?"
"$PY" -I "$REPO/scripts/analysis/compare_conflict_creation_20261206.py" >> "$LOG/ext_watch.log" 2>&1
note "compare rc=$? (machine stays up)"
