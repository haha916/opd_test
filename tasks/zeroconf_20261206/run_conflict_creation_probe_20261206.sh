#!/bin/bash
# Conflict-creation probe (2026-12-06 night): does FKL training turn
# base-zero-conflict positions into sign-reversed ones (RKL does not)?
# Runs the 12-05 conflict probe on the two 600-step zeroconf finals at
# flag-defined pool regions: zc760 / hi760 / lo760 / ll500 (2,540 pos).
# Base reference = 12-05 full-probe per-position CSVs (join on traj,pos).
# Best-effort stage, chained after the ext-queue watcher; NO shutdown.
set -uo pipefail
REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
ROOT=$REPO/outputs/zeroconf_20261206
OUT=$REPO/outputs/conflict_creation_20261206
LOG=$REPO/outputs/logs/zeroconf_20261206
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}
mkdir -p "$OUT" "$LOG"

for arm in zeroconf_rkl zeroconf_fkl; do
  ckpt=$ROOT/$arm/train_ext/run1/step_0600
  if [ ! -d "$ckpt" ]; then echo "[$(date '+%F %T')] MISSING $ckpt" | tee -a "$LOG/probe_creation.log"; exit 4; fi
  echo "[$(date '+%F %T')] PROBE $arm at $ckpt" | tee -a "$LOG/probe_creation.log"
  "$PY" -I "$REPO/scripts/analysis/probe_logit_conflict.py" \
    --student "$ckpt" --teacher "$TEACHER" \
    --positions-npz "$REPO/tasks/zeroconf_20261206/probe_positions.npz" \
    --spec zcflags --param-cos none --batch-size 8 \
    --out-dir "$OUT/$arm" >> "$LOG/probe_creation.log" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] probe $arm rc=$rc" | tee -a "$LOG/probe_creation.log"
  [ "$rc" -ne 0 ] && exit "$rc"
done
echo "[$(date '+%F %T')] probes done" | tee -a "$LOG/probe_creation.log"
