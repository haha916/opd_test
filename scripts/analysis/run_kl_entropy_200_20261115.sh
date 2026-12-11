#!/bin/bash
# 200-step fixed-position RKL on the high-KL x mid-H_S x low-H_T set.
#
# Mask: outputs/fixed_positions_20261115/kl_hs_ht_positions.npz
#   primary flag kl1_hs02_12_ht02: RKL1>=1, H_S in [0.2,1.2), H_T<0.2
#   1,585 positions (1.83% of the pool), all 64 trajectories, 7..83 per traj,
#   28.3% of the full-RKL 500-step absolute KL drop, median dR 1.705 (87% rel).
#
# Usage: bash scripts/analysis/run_kl_entropy_200_20261115.sh [flag]
#   optional flags: kl03_hs02_12_ht02, kl1_hs02_12_ht06, kl1_hs01_15_ht02
# The script refuses to start without a visible GPU (this machine may be in
# CPU-only mode).  No shutdown at the end.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/fixed_positions_20261115/kl_hs_ht_positions.npz
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
P=$REPO/outputs/fixed_positions_20261115
E=$P/eval
L=$REPO/outputs/logs/kl_entropy_200_20261115
FLAG=${1:-kl1_hs02_12_ht02}

mkdir -p "$P" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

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
