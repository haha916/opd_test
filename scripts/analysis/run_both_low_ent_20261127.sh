#!/bin/bash
# Train RKL and FKL separately on H_S<1, H_T<1, RKL1>0.2 (9,402 positions).
# Weights are kept. Queue after the three FKL arms finish.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
WAIT=$REPO/outputs/fkl_arms_20261127/QUEUE_DONE
POS=$REPO/outputs/both_low_ent_20261127/positions.npz
RKL_ROOT=$REPO/outputs/both_low_ent_rkl_lr3e6_20261127/train
FKL_ROOT=$REPO/outputs/both_low_ent_fkl_lr3e6_20261127/train
CMP=$REPO/outputs/both_low_ent_vs_base_20261127
LOG=$REPO/outputs/logs/both_low_ent_20261127
mkdir -p "$RKL_ROOT" "$FKL_ROOT" "$CMP/eval" "$LOG"

echo "[$(date '+%F %T')] waiting for FKL arms pipeline ($WAIT)"
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 28800 ]; then
    echo "[$(date '+%F %T')] timeout waiting for FKL arms"; exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] FKL arms done; starting both-low-entropy arms"

if [ ! -f "$POS" ]; then
  echo "[$(date '+%F %T')] missing mask: $POS"; exit 2
fi
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%F %T')] no GPU"; exit 3
fi

check_space() {
  local avail
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 4 ]; then
    echo "[$(date '+%F %T')] only ${avail}G free on /root/autodl-tmp"; return 1
  fi
  return 0
}

echo "[$(date '+%F %T')] TRAIN RKL on both-low-entropy positions"
check_space || exit 2
"$PY" -I "$TRAIN" --positions-npz "$POS" --flag hs_lt1_ht_lt1_rkl02 \
  --loss rkl --steps 200 --lr 3e-6 --out-dir "$RKL_ROOT" \
  > "$LOG/rkl_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] RKL train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$RKL_ROOT/step_0200/model.safetensors" ]; then
  echo "RKL training failed"; tail -40 "$LOG/rkl_train.log"; exit 1
fi

echo "[$(date '+%F %T')] TRAIN FKL on both-low-entropy positions"
check_space || exit 2
"$PY" -I "$TRAIN" --positions-npz "$POS" --flag hs_lt1_ht_lt1_rkl02 \
  --loss fkl --steps 200 --lr 3e-6 --out-dir "$FKL_ROOT" \
  > "$LOG/fkl_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] FKL train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$FKL_ROOT/step_0200/model.safetensors" ]; then
  echo "FKL training failed"; tail -40 "$LOG/fkl_train.log"; exit 1
fi

echo "[$(date '+%F %T')] EVAL per-position pool RKL/FKL"
"$PY" -I "$REPO/scripts/analysis/eval_pool_position_kl.py" \
  --positions-npz "$POS" \
  --models base="$BASE" rkl="$RKL_ROOT/step_0200" fkl="$FKL_ROOT/step_0200" \
  --device cuda --max-response 7168 --segment 2048 --chunk 128 \
  --out "$CMP/eval/pool_position_kl.npz" > "$LOG/eval_pool.log" 2>&1
echo "[$(date '+%F %T')] pool eval rc=$?"

"$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --models base="$BASE" rkl="$RKL_ROOT/step_0200" fkl="$FKL_ROOT/step_0200" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" > "$LOG/eval_repl64.log" 2>&1
echo "[$(date '+%F %T')] repl64 eval rc=$?"

"$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --models base="$BASE" rkl="$RKL_ROOT/step_0200" fkl="$FKL_ROOT/step_0200" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" > "$LOG/eval_teacher.log" 2>&1
echo "[$(date '+%F %T')] teacher eval rc=$?"

"$PY" -I "$REPO/scripts/analysis/analyze_both_low_ent.py" \
  --position-kl "$CMP/eval/pool_position_kl.npz" \
  --positions-npz "$POS" \
  --rkl-metrics "$RKL_ROOT/metrics.jsonl" \
  --fkl-metrics "$FKL_ROOT/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] analyze rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze.log"; exit 1; fi

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; weights at $RKL_ROOT/step_0200 and $FKL_ROOT/step_0200"
