#!/bin/bash
# Watch the queued 2026-11-18 arms and compute exact full-vocab FKL/RKL on
# the held-out repl64 trajectories while each checkpoint still exists
# (the benchmark eval deletes weights after it finishes).
#
# Arms: TA-OPD -> TIP -> EOPD (step_0200 each).
# Output: outputs/<arm>/eval/holdout_kl.json
# Log:    outputs/logs/holdout_kl_watch_20261118.log
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
LOG=$REPO/outputs/logs/holdout_kl_watch_20261118.log
ARMS=(taopd_lr3e6_20261118 tip_lr3e6_20261118 eopd_lr3e6_20261118)
mkdir -p "$(dirname "$LOG")"

echo "[$(date '+%F %T')] watcher start: ${ARMS[*]}" >> "$LOG"
deadline=$(( $(date +%s) + 86400 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  done_count=0
  for arm in "${ARMS[@]}"; do
    ckpt=$REPO/outputs/$arm/train/step_0200
    out=$REPO/outputs/$arm/eval/holdout_kl.json
    if [ -f "$out" ]; then
      done_count=$((done_count + 1))
      continue
    fi
    if [ -d "$ckpt" ] && [ -f "$ckpt/config.json" ] \
       && [ -f "$REPO/outputs/$arm/train/final.json" ]; then
      if pgrep -f "eval_holdout_kl.py.*$arm" >/dev/null 2>&1; then
        continue
      fi
      echo "[$(date '+%F %T')] running holdout KL for $arm" >> "$LOG"
      "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
        --models "base=$BASE" "$arm=$ckpt" \
        --base-name base --device cpu --threads 20 \
        --out "$out" >> "$LOG" 2>&1
      rc=$?
      echo "[$(date '+%F %T')] $arm rc=$rc" >> "$LOG"
    elif [ -f "$REPO/outputs/$arm/eval/all_summary.json" ]; then
      # checkpoint already deleted and no metric was produced
      if [ ! -f "$REPO/outputs/$arm/eval/holdout_kl.missed" ]; then
        echo "[$(date '+%F %T')] MISSED $arm: checkpoint gone before metric" \
          >> "$LOG"
        touch "$REPO/outputs/$arm/eval/holdout_kl.missed"
      fi
      done_count=$((done_count + 1))
    fi
  done
  if [ "$done_count" -eq "${#ARMS[@]}" ]; then
    echo "[$(date '+%F %T')] all arms accounted for; watcher exit" >> "$LOG"
    exit 0
  fi
  sleep 60
done
echo "[$(date '+%F %T')] watcher timeout" >> "$LOG"
exit 4
