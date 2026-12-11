#!/bin/bash
# 200-step RKL on the merged "stuck + nearest repairable twin" mask, then
# evaluate the checkpoint.
#
# Mask: outputs/stuck_twin_20261116/positions.npz, flag "merged"
#   stuck      = RKL1 >= 1 and 500-step relative drop < 10%   (1,962)
#   repairable = RKL1 >= 1 and relative drop >= 50%            (4,555)
#   matched    = nearest repairable in 11-d distribution space (1,063)
#   merged     = 3,025 positions (3.48% of the pool)
#
# Queue: waits for the 200-step selective-FKL run's eval to finish so the GPU
# is free, then trains exactly 200 steps and evaluates aime24/aime25/amc23
# (n=4, 32k, non-thinking, base tokenizer).
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/stuck_twin_20261116/positions.npz
OUT=$REPO/outputs/stuck_twin_20261116/merged_k1
E=$REPO/outputs/stuck_twin_20261116/eval/merged_k1
L=$REPO/outputs/logs/stuck_twin_20261116
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
FLAG=merged
WAIT=$REPO/outputs/static_rkl_dynamic_fkl_200_20261116/eval/fkl_effective/all_summary.json

mkdir -p "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 28800 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] previous run eval done; starting $FLAG"
sleep 60

if [ ! -f "$POS" ]; then
  echo "[$(date +%H:%M:%S)] mask missing: $POS"
  exit 1
fi
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] START $FLAG (avail=${avail}G)"
"$PY" "$S" --positions-npz "$POS" --flag "$FLAG" --steps 200 \
  --out-dir "$OUT" > "$L/train_${FLAG}.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_${FLAG}.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag "${FLAG}_k1" \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_${FLAG}.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed"
  tail -40 "$L/eval_${FLAG}.log"
  exit 1
fi
echo "[$(date +%H:%M:%S)] DONE $FLAG"
