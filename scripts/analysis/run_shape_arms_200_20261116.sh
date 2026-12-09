#!/bin/bash
# Four 200-step masked-RKL arms by entropy shape, restricted to RKL1 > 0.2.
# Each arm: train 200 steps -> evaluate -> delete the checkpoint (keep eval).
#
# Masks in outputs/shape_arms_20261116/positions.npz:
#   sharp_sharp : H_S<0.5, H_T<0.5     2,476
#   sharp_broad : H_S<0.5, H_T>=0.5    3,987
#   broad_sharp : H_S>=0.5, H_T<0.5    3,582
#   broad_broad : H_S>=0.5, H_T>=0.5   8,976
#
# Queue: waits for the low-KL 200-step eval to finish, then runs the four arms
# sequentially.  Weights are removed after a successful evaluation.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/shape_arms_20261116/positions.npz
ROOT=$REPO/outputs/shape_arms_20261116
L=$REPO/outputs/logs/shape_arms_20261116
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
WAIT=$REPO/outputs/lowkl_20261116/eval/rkl_200/all_summary.json

mkdir -p "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 43200 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] low-KL eval done; starting shape arms"
sleep 60

if [ ! -f "$POS" ]; then
  echo "[$(date +%H:%M:%S)] mask missing: $POS"
  exit 1
fi

for flag in sharp_broad broad_sharp broad_broad sharp_sharp; do
  OUT=$ROOT/$flag
  E=$ROOT/eval/$flag
  mkdir -p "$OUT" "$E"

  if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    echo "[$(date +%H:%M:%S)] no GPU visible; abort"
    exit 3
  fi
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] only ${avail}G free; abort before $flag"
    exit 2
  fi

  echo "[$(date +%H:%M:%S)] START $flag (avail=${avail}G)"
  "$PY" "$S" --positions-npz "$POS" --flag "$flag" --steps 200 \
    --out-dir "$OUT" > "$L/train_${flag}.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train $flag rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: training failed for $flag"
    tail -40 "$L/train_${flag}.log"
    exit 1
  fi

  "$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
    --model-path "$OUT/step_0200" \
    --tokenizer-path "$BASE_MODEL" \
    --tag "shape_${flag}_200" \
    --benchmarks aime24 aime25 amc23 \
    --out-dir "$E" \
    --n 4 --max-tokens 32768 --max-model-len 34000 \
    --gpu-memory-utilization 0.9 --max-num-seqs 12 \
    --no-enable-thinking > "$L/eval_${flag}.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] eval $flag rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: eval failed for $flag; keeping weights"
    tail -40 "$L/eval_${flag}.log"
    exit 1
  fi

  # evaluation succeeded: delete the weights, keep config/mask/metrics
  rm -rf "$OUT/step_0200"
  echo "[$(date +%H:%M:%S)] DONE $flag; weights deleted"
done
echo "[$(date +%H:%M:%S)] ALL SHAPE ARMS DONE"
