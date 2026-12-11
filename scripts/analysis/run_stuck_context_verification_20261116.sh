#!/bin/bash
# Verify why stuck positions do not repair: context twin vs loss geometry vs
# parameter-space lock-in.  Three 200-step arms, queued after the shape arms.
#
# Arms:
#   context_twin : RKL on stuck + context-matched repairable twins (3,038)
#   stuck_only   : RKL on stuck only (1,962)  [control]
#   stuck_dynfkl : dynamic FKL on stuck only (1,962)  [cold-target test]
#
# Each arm: train -> eval -> per-position CPU RKL/logp analysis -> delete weights.
# Plan: outputs/stuck_context_verification_20261116/PLAN_zh.md
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
RRKL=$REPO/scripts/analysis/record_checkpoint_rkl_cpu.py
RLOG=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
ROOT=$REPO/outputs/stuck_context_verification_20261116
STUCK_POS=$REPO/outputs/stuck_twin_20261116/positions.npz
CTX_POS=$ROOT/context_positions.npz
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
L=$REPO/outputs/logs/stuck_context_verification_20261116
WAIT=$REPO/outputs/shape_arms_20261116/eval/sharp_sharp/all_summary.json

mkdir -p "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 50400 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] shape arms done; starting stuck-context verification"
sleep 60

run_arm () {
  local ARM=$1 POS=$2 FLAG=$3 LOSS=$4
  local OUT=$ROOT/$ARM
  local E=$ROOT/eval/$ARM
  mkdir -p "$OUT" "$E"

  if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    echo "[$(date +%H:%M:%S)] no GPU visible; abort"
    exit 3
  fi
  local avail
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] only ${avail}G free; abort before $ARM"
    exit 2
  fi
  if [ ! -f "$POS" ]; then
    echo "[$(date +%H:%M:%S)] mask missing: $POS"
    exit 1
  fi

  if [ "$LOSS" = "dynamic_fkl" ]; then
    echo "[$(date +%H:%M:%S)] smoke test dynamic_fkl for $ARM"
    rm -rf "$OUT/_smoke"
    "$PY" "$S" --positions-npz "$POS" --flag "$FLAG" --loss dynamic_fkl \
      --steps 1 --out-dir "$OUT/_smoke" > "$L/smoke_${ARM}.log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
      echo "[$(date +%H:%M:%S)] SMOKE FAILED for $ARM; abort (CT/SR already done)"
      tail -40 "$L/smoke_${ARM}.log"
      exit 1
    fi
    rm -rf "$OUT/_smoke"
  fi

  echo "[$(date +%H:%M:%S)] START $ARM (flag=$FLAG loss=$LOSS avail=${avail}G)"
  "$PY" "$S" --positions-npz "$POS" --flag "$FLAG" --loss "$LOSS" \
    --steps 200 --out-dir "$OUT" > "$L/train_${ARM}.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] train $ARM rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: training failed for $ARM"
    tail -40 "$L/train_${ARM}.log"
    exit 1
  fi

  "$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
    --model-path "$OUT/step_0200" \
    --tokenizer-path "$BASE_MODEL" \
    --tag "${ARM}_200" \
    --benchmarks aime24 aime25 amc23 \
    --out-dir "$E" \
    --n 4 --max-tokens 32768 --max-model-len 34000 \
    --gpu-memory-utilization 0.9 --max-num-seqs 12 \
    --no-enable-thinking > "$L/eval_${ARM}.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] eval $ARM rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: eval failed for $ARM; keeping weights"
    tail -40 "$L/eval_${ARM}.log"
    exit 1
  fi

  # per-position analysis on CPU (checkpoint still present)
  echo "[$(date +%H:%M:%S)] per-position RKL for $ARM"
  "$PY" -I "$RRKL" --checkpoint "$OUT/step_0200" \
    --positions-npz "$POS" --flag "$FLAG" \
    --out-dir "$OUT/checkpoint_rkl" > "$L/rkl_${ARM}.log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] WARN: per-position RKL failed for $ARM"; }
  echo "[$(date +%H:%M:%S)] per-position logp for $ARM"
  "$PY" -I "$RLOG" --checkpoint "$OUT/step_0200" \
    --positions-npz "$POS" --flag "$FLAG" \
    --out-dir "$OUT/checkpoint_logp" > "$L/logp_${ARM}.log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] WARN: per-position logp failed for $ARM"; }

  rm -rf "$OUT/step_0200"
  echo "[$(date +%H:%M:%S)] DONE $ARM; weights deleted"
}

run_arm context_twin "$CTX_POS" context_merged rkl
run_arm stuck_only "$STUCK_POS" stuck rkl
run_arm stuck_dynfkl "$STUCK_POS" stuck dynamic_fkl

echo "[$(date +%H:%M:%S)] ALL STUCK-CONTEXT ARMS DONE"
