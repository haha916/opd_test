#!/bin/bash
# Wait until highkl retrain saves step_0200, then:
#   1) stop the old retrain queue before its highkl eval,
#   2) run the new dynamic-FKL(5%,1%) arm,
#   3) run highkl eval-only (keep weights),
#   4) run TIP then TA-OPD retrains (delete weights).
# TIDE's existing queue waits for TA-OPD and will start afterwards.
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
CKPT=$REPO/outputs/highkl_dyn_T1p1_20261119/train/step_0200
LOG=$REPO/outputs/logs/insert_dynfkl5_20261119.log
mkdir -p "$(dirname "$LOG")"

echo "[$(date '+%F %T')] waiting for $CKPT" >> "$LOG"
deadline=$(( $(date +%s) + 21600 ))
while [ ! -d "$CKPT" ]; do
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "[$(date '+%F %T')] timeout waiting highkl ckpt" >> "$LOG"
    exit 4
  fi
  sleep 10
done
echo "[$(date '+%F %T')] highkl ckpt exists; stopping old retrain queue/eval" >> "$LOG"

pkill -f "run_highkl_tip_taopd_retrain_20261119.sh" 2>/dev/null || true
pkill -f "eval_ckpt_bench.py" 2>/dev/null || true
pkill -f "train_fixed_pool_dynamic_tip.py" 2>/dev/null || true
pkill -f "train_fixed_pool_dynamic_taopd.py" 2>/dev/null || true
pkill -f "vllm" 2>/dev/null || true
sleep 20

# wait for GPU to be free
for i in $(seq 1 60); do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  if [ "${mem:-99999}" -lt 2000 ]; then break; fi
  sleep 10
done
echo "[$(date '+%F %T')] GPU mem=${mem:-?} MiB; starting new arm" >> "$LOG"

bash "$REPO/scripts/analysis/run_dynfkl5_20261119.sh" >> "$LOG" 2>&1
echo "[$(date '+%F %T')] new arm rc=$?" >> "$LOG"

bash "$REPO/scripts/analysis/run_highkl_eval_only_20261119.sh" >> "$LOG" 2>&1
echo "[$(date '+%F %T')] highkl eval-only rc=$?" >> "$LOG"

bash "$REPO/scripts/analysis/run_tip_taopd_retrain_20261119.sh" >> "$LOG" 2>&1
echo "[$(date '+%F %T')] TIP/TA-OPD rc=$?" >> "$LOG"

echo "[$(date '+%F %T')] insertion queue done" >> "$LOG"
