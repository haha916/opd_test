#!/bin/bash
# bb3600 (broad_broad random 4.1%) static-mask runs:
#   1) RKL 200 steps, lr 3e-6, save weights
#   2) FKL 200 steps, lr 3e-6, save weights
#   3) held-out RKL/FKL on the 64 non-training fixed trajectories
#   4) held-out RKL/FKL on teacher-generated aime24/aime25/amc23
# No benchmark accuracy eval.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_HOLD=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_TEACH=$REPO/scripts/analysis/eval_teacher_eval_kl.py
ANALYZE=$REPO/scripts/analysis/analyze_bb3600_rkl_fkl.py
POS=$REPO/outputs/shape_arms_20261116/positions_bb3600.npz
FLAG=broad_broad_3600
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
RKL=$REPO/outputs/bb3600_rkl_lr3e6_20261126
FKL=$REPO/outputs/bb3600_fkl_lr3e6_20261126
CMP=$REPO/outputs/bb3600_compare_20261126
LOG=$REPO/outputs/logs/bb3600_lr3e6_20261126
mkdir -p "$RKL/train" "$FKL/train" "$CMP/eval" "$LOG"

echo "[$(date '+%F %T')] start bb3600 RKL/FKL lr3e-6"
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "no GPU"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 10 ]; then
  echo "only ${avail}G free; abort"; exit 2
fi

echo "[$(date '+%F %T')] TRAIN RKL"
"$PY" -I "$TRAIN" --positions-npz "$POS" --flag "$FLAG" --loss rkl \
  --steps 200 --lr 3e-6 --out-dir "$RKL/train" \
  > "$LOG/rkl_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] RKL train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$RKL/train/step_0200" ]; then
  echo "RKL training failed"; tail -40 "$LOG/rkl_train.log"; exit 1
fi

avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 8 ]; then
  echo "only ${avail}G free before FKL; abort"; exit 2
fi

echo "[$(date '+%F %T')] TRAIN FKL"
"$PY" -I "$TRAIN" --positions-npz "$POS" --flag "$FLAG" --loss fkl \
  --steps 200 --lr 3e-6 --out-dir "$FKL/train" \
  > "$LOG/fkl_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] FKL train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$FKL/train/step_0200" ]; then
  echo "FKL training failed"; tail -40 "$LOG/fkl_train.log"; exit 1
fi

echo "[$(date '+%F %T')] EVAL held-out repl64"
"$PY" -I "$EVAL_HOLD" \
  --models base="$BASE" rkl="$RKL/train/step_0200" fkl="$FKL/train/step_0200" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" \
  > "$LOG/eval_repl64.log" 2>&1
echo "[$(date '+%F %T')] repl64 eval rc=$?"

echo "[$(date '+%F %T')] EVAL held-out teacher-generated eval set"
"$PY" -I "$EVAL_TEACH" \
  --models base="$BASE" rkl="$RKL/train/step_0200" fkl="$FKL/train/step_0200" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" \
  > "$LOG/eval_teacher.log" 2>&1
echo "[$(date '+%F %T')] teacher-eval rc=$?"

echo "[$(date '+%F %T')] ANALYZE"
"$PY" -I "$ANALYZE" \
  --rkl-metrics "$RKL/train/metrics.jsonl" \
  --fkl-metrics "$FKL/train/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
echo "[$(date '+%F %T')] analyze rc=$?"

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; weights kept at $RKL/train/step_0200 and $FKL/train/step_0200"
