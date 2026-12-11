#!/bin/bash
# Extend the two dynamic-entropy pilot arms from 50 to 200 steps and evaluate.
#
#   entropy_dyn (direction lt): RKL only at positions with H_S < H_T
#                               (teacher flatter than student)
#   entropy_gt  (direction gt): RKL only at positions with H_S > H_T
#                               (student flatter than teacher)
#
# Same fixed 64 trajectories, lr 1e-6, wd 0.01, bs 64, seed 0, margin 0 as the
# 50-step pilot arms in outputs/pilot_20261112.  Each arm saves its final
# checkpoint and is evaluated on aime24/aime25/amc23, n=4, 32k, non-thinking,
# base tokenizer (same protocol as the OPD curve and the all-RKL checkpoints).
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_entropy.py
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
R=$REPO/outputs/entropy_arms_200_20261114
L=$REPO/outputs/logs/entropy_arms_200_20261114
mkdir -p "$R" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

eval_one() {
  name=$1
  if [ -f "$R/eval/$name/all_summary.json" ]; then
    echo "[$(date +%H:%M:%S)] skip eval $name: already complete"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] eval $name: $R/$name/step_0200"
  "$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
    --model-path "$R/$name/step_0200" \
    --tokenizer-path "$BASE" \
    --tag "$name" \
    --benchmarks aime24 aime25 amc23 \
    --out-dir "$R/eval/$name" \
    --n 4 --max-tokens 32768 --max-model-len 34000 \
    --gpu-memory-utilization 0.9 --max-num-seqs 12 \
    --no-enable-thinking > "$L/eval_$name.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] eval $name rc=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] EVAL FAILED $name"
    tail -40 "$L/eval_$name.log"
    exit 1
  fi
}

run_arm() {
  direction=$1
  name=$2
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  echo "[$(date +%H:%M:%S)] START $name (direction=$direction) avail=${avail}G"
  if [ "${avail:-0}" -lt 6 ]; then
    echo "[$(date +%H:%M:%S)] ABORT: only ${avail}G free before $name"
    exit 2
  fi
  "$PY" "$S" --direction "$direction" --steps 200 \
    --out-dir "$R/$name" > "$L/train_$name.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train $name rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$R/$name/step_0200/config.json" ]; then
    echo "[$(date +%H:%M:%S)] TRAIN FAILED $name"
    tail -40 "$L/train_$name.log"
    exit 1
  fi
}

run_arm lt entropy_dyn
eval_one entropy_dyn

run_arm gt entropy_gt
eval_one entropy_gt

echo "[$(date +%H:%M:%S)] ALL DONE"
