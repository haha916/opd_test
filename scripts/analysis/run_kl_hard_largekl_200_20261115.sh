#!/bin/bash
# 200-step RKL on all response positions EXCEPT the large-KL hard-to-repair set.
#
# Mask: outputs/kl_hard_largekl_20261115/positions.npz
#   hard_largekl_ge03 = nontrivial (RKL1 >= 0.01), relative 500-step RKL drop
#   < 10% (including positions whose RKL rose), and RKL1 >= 0.3.
#   This drops the low-KL tail of the old hard set (RKL1 0.01-0.3).
#   4,576 positions excluded (5.27%), 82,227 kept (94.73%), all 64 trajectories.
#   The excluded set carries 42.8% of the full-RKL 500-step remaining RKL.
#
# Everything else matches the other fixed-pool 200-step arms: lr 1e-6,
# wd 0.01, bs 64, seed 0, AdamW, grad clip 1.0; eval = aime24/aime25/amc23,
# n=4, 32k, non-thinking, base tokenizer.
#
# Waits (up to 6h) for the random-control eval to finish so the GPU is free.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/kl_hard_largekl_20261115/positions.npz
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
P=$REPO/outputs/kl_hard_largekl_20261115
E=$P/eval
L=$REPO/outputs/logs/kl_hard_largekl_20261115
FLAG=${1:-all_but_hard_largekl_ge03}
RAND_EVAL=$REPO/outputs/fixed_positions_20261115/eval/rand_same_size_1585/all_summary.json

mkdir -p "$P" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$RAND_EVAL" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 21600 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $RAND_EVAL; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] random-control eval done; starting $FLAG"
sleep 30

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; refusing to start (CPU-only mode)"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 4 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free on data disk; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] START $FLAG (avail=${avail}G)"
"$PY" "$S" \
  --positions-npz "$POS" --flag "$FLAG" --steps 200 \
  --out-dir "$P/$FLAG" > "$L/train_${FLAG}.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$P/$FLAG/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_${FLAG}.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$P/$FLAG/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag "$FLAG" \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E/$FLAG" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_${FLAG}.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/$FLAG/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed"
  tail -40 "$L/eval_${FLAG}.log"
  exit 1
fi
echo "[$(date +%H:%M:%S)] DONE $FLAG"
