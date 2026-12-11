#!/bin/bash
# 200-step RKL on positions with a large 500-step KL drop but incomplete
# teacher>1% support coverage, then evaluate.
#
# Mask: outputs/partial_cov_20261116/positions.npz, flag "partial_cov"
#   RKL1 >= 0.3, relative drop >= 50%, and at step500 at least one teacher
#   token with p_T>1% has p_S<=1%.  3,250 positions (3.74%), 64/64 traj.
#
# Queue: waits for the stuck+twin 200-step eval to finish so the GPU is free.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/partial_cov_20261116/positions.npz
OUT=$REPO/outputs/partial_cov_20261116/rkl_200
E=$REPO/outputs/partial_cov_20261116/eval/rkl_200
L=$REPO/outputs/logs/partial_cov_20261116
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
FLAG=partial_cov
WAIT=$REPO/outputs/stuck_twin_20261116/eval/merged_k1/all_summary.json

mkdir -p "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 32400 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] stuck-twin eval done; starting $FLAG"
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
  --tag "${FLAG}_rkl_200" \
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
