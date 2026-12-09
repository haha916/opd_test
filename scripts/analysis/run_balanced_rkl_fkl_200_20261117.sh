#!/bin/bash
# Train RKL on positions whose reference RKL and FKL relative drops are close.
#
# Mask: outputs/balanced_rkl_fkl_20261117/positions.npz, flag "balanced"
#   |rkl_rel - fkl_rel| <= 0.1, both >= 0.5, rkl1 >= 0.3, fkl1 >= 0.3
#   3,435 positions (4.0%), 64/64 trajectories.
#
# Queue: waits for the broad_broad-3600 control eval to finish.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/balanced_rkl_fkl_20261117/positions.npz
OUT=$REPO/outputs/balanced_rkl_fkl_20261117/rkl_200
E=$REPO/outputs/balanced_rkl_fkl_20261117/eval
L=$REPO/outputs/logs/balanced_rkl_fkl_20261117
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
RRKL=$REPO/scripts/analysis/record_checkpoint_rkl_cpu.py
RLOG=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
WAIT=$REPO/outputs/shape_arms_20261116/eval/bb3600/all_summary.json

mkdir -p "$OUT" "$E" "$L"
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
echo "[$(date +%H:%M:%S)] bb3600 eval done; starting balanced_rkl_fkl"
sleep 60

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] START balanced (avail=${avail}G)"
"$PY" "$S" --positions-npz "$POS" --flag balanced --steps 200 \
  --out-dir "$OUT" > "$L/train.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag balanced_rkl_fkl_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval.log"
  exit 1
fi

"$PY" -I "$RRKL" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag balanced \
  --out-dir "$OUT/checkpoint_rkl" > "$L/rkl.log" 2>&1 || true
"$PY" -I "$RLOG" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag balanced \
  --out-dir "$OUT/checkpoint_logp" > "$L/logp.log" 2>&1 || true

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE balanced; weights deleted"
