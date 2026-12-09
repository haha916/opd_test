#!/bin/bash
# EOPD on the bb3600 static mask: RKL at all selected positions +
# alpha * FKL where H_T > tau.  200 steps, lr 3e-6, weights kept.
# Re-evaluate base/rkl/fkl/eopd on the same two held-outs.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_HOLD=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_TEACH=$REPO/scripts/analysis/eval_teacher_eval_kl.py
ANALYZE=$REPO/scripts/analysis/analyze_bb3600_arms.py
POS=$REPO/outputs/shape_arms_20261116/positions_bb3600.npz
FLAG=broad_broad_3600
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
RKL=$REPO/outputs/bb3600_rkl_lr3e6_20261126/train/step_0200
FKL=$REPO/outputs/bb3600_fkl_lr3e6_20261126/train/step_0200
EOPD=$REPO/outputs/bb3600_eopd_lr3e6_20261126/train
CMP=$REPO/outputs/bb3600_compare_mixed_20261126
LOG=$REPO/outputs/logs/bb3600_eopd_lr3e6_20261126
mkdir -p "$EOPD" "$CMP/eval" "$LOG"

echo "[$(date '+%F %T')] start bb3600 EOPD lr3e-6"
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "no GPU"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "only ${avail}G free; abort"; exit 2
fi

echo "[$(date '+%F %T')] TRAIN EOPD (tau=0.8, alpha=1.0)"
"$PY" -I "$TRAIN" --positions-npz "$POS" --flag "$FLAG" \
  --loss eopd --eopd-tau 0.8 --eopd-alpha 1.0 \
  --steps 200 --lr 3e-6 --out-dir "$EOPD" \
  > "$LOG/eopd_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] EOPD train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$EOPD/step_0200" ]; then
  echo "EOPD training failed"; tail -40 "$LOG/eopd_train.log"; exit 1
fi

echo "[$(date '+%F %T')] EVAL held-out repl64"
"$PY" -I "$EVAL_HOLD" \
  --models base="$BASE" rkl="$RKL" fkl="$FKL" eopd="$EOPD/step_0200" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" \
  > "$LOG/eval_repl64.log" 2>&1
echo "[$(date '+%F %T')] repl64 eval rc=$?"

echo "[$(date '+%F %T')] EVAL held-out teacher-generated eval set"
"$PY" -I "$EVAL_TEACH" \
  --models base="$BASE" rkl="$RKL" fkl="$FKL" eopd="$EOPD/step_0200" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" \
  > "$LOG/eval_teacher.log" 2>&1
echo "[$(date '+%F %T')] teacher-eval rc=$?"

echo "[$(date '+%F %T')] ANALYZE"
"$PY" -I "$ANALYZE" \
  --arms rkl="$REPO/outputs/bb3600_rkl_lr3e6_20261126/train/metrics.jsonl" \
         fkl="$REPO/outputs/bb3600_fkl_lr3e6_20261126/train/metrics.jsonl" \
         eopd="$EOPD/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
echo "[$(date '+%F %T')] analyze rc=$?"

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; EOPD weights kept at $EOPD/step_0200"
