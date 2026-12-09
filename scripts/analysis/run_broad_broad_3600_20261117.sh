#!/bin/bash
# Control for the broad_broad mask size: 3,600 randomly selected
# broad_broad positions (vs the full 8,976 arm that scored 32.01%).
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask.py
POS=$REPO/outputs/shape_arms_20261116/positions_bb3600.npz
OUT=$REPO/outputs/shape_arms_20261116/bb3600
E=$REPO/outputs/shape_arms_20261116/eval/bb3600
L=$REPO/outputs/logs/shape_arms_20261116
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
RRKL=$REPO/scripts/analysis/record_checkpoint_rkl_cpu.py
RLOG=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] START broad_broad_3600 (avail=${avail}G)"
"$PY" "$S" --positions-npz "$POS" --flag broad_broad_3600 --steps 200 \
  --out-dir "$OUT" > "$L/train_broad_broad_3600.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_broad_broad_3600.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag shape_broad_broad_3600_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_broad_broad_3600.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_broad_broad_3600.log"
  exit 1
fi

"$PY" -I "$RRKL" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag broad_broad_3600 \
  --out-dir "$OUT/checkpoint_rkl" > "$L/rkl_broad_broad_3600.log" 2>&1 || true
"$PY" -I "$RLOG" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag broad_broad_3600 \
  --out-dir "$OUT/checkpoint_logp" > "$L/logp_broad_broad_3600.log" 2>&1 || true

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE broad_broad_3600; weights deleted"
