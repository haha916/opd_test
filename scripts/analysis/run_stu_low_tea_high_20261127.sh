#!/bin/bash
# Train RKL on positions with H_S<1, H_T>1, RKL1>0.2 (2,889 positions).
# Queue after the stu-high/tea-low pipeline finishes, then evaluate:
#   1) per-position RKL/FKL on the 64-trajectory training pool
#   2) held-out repl64
#   3) teacher-generated aime24/aime25/amc23
#   4) compare against base, full05 and full10
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
FULL05=$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/step_0200
FULL10=$REPO/outputs/highent1_full_rkl_lr3e6_20261127/train/step_0200
NEW_ROOT=$REPO/outputs/stu_low_tea_high_rkl_lr3e6_20261127/train
NEW=$NEW_ROOT/step_0200
POS=$REPO/outputs/stu_low_tea_high_20261127/positions.npz
CMP=$REPO/outputs/stu_low_tea_high_vs_base_20261127
LOG=$REPO/outputs/logs/stu_low_tea_high_20261127
WAIT=$REPO/outputs/stu_high_tea_low_vs_base_20261127/QUEUE_DONE
mkdir -p "$NEW_ROOT" "$CMP/eval" "$LOG"

echo "[$(date '+%F %T')] waiting for previous pipeline ($WAIT)"
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 28800 ]; then
    echo "[$(date '+%F %T')] timeout waiting for previous pipeline"; exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] previous pipeline done; starting new arm"

for f in "$FULL05" "$FULL10" "$POS"; do
  if [ ! -e "$f" ]; then
    echo "[$(date '+%F %T')] missing $f"; exit 2
  fi
done
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%F %T')] no GPU"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 4 ]; then
  echo "[$(date '+%F %T')] only ${avail}G free; abort"; exit 2
fi

echo "[$(date '+%F %T')] TRAIN new arm (H_S<1, H_T>1, RKL>0.2; 2,889 positions)"
"$PY" -I "$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py" \
  --positions-npz "$POS" --flag hs_lt1_ht_gt1_rkl02 --loss rkl \
  --steps 200 --lr 3e-6 --out-dir "$NEW_ROOT" \
  > "$LOG/train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$NEW" ]; then
  echo "training failed"; tail -40 "$LOG/train.log"; exit 1
fi

echo "[$(date '+%F %T')] EVAL per-position pool RKL/FKL"
"$PY" -I "$REPO/scripts/analysis/eval_pool_position_kl.py" \
  --positions-npz "$POS" \
  --models base="$BASE" new="$NEW" full05="$FULL05" full10="$FULL10" \
  --device cuda --max-response 7168 --segment 2048 --chunk 128 \
  --out "$CMP/eval/pool_position_kl.npz" \
  > "$LOG/eval_pool_position.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] pool eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_pool_position.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out repl64"
"$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --models base="$BASE" new="$NEW" full05="$FULL05" full10="$FULL10" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" \
  > "$LOG/eval_repl64.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] repl64 eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_repl64.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out teacher-generated benchmark set"
"$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --models base="$BASE" new="$NEW" full05="$FULL05" full10="$FULL10" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" \
  > "$LOG/eval_teacher.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] teacher eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_teacher.log"; exit 1; fi

echo "[$(date '+%F %T')] ANALYZE new vs base / full05 / full10"
"$PY" -I "$REPO/scripts/analysis/analyze_stu_low_tea_high.py" \
  --position-kl "$CMP/eval/pool_position_kl.npz" \
  --positions-npz "$POS" \
  --new-metrics "$NEW_ROOT/metrics.jsonl" \
  --full05-metrics "$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl" \
  --full10-metrics "$REPO/outputs/highent1_full_rkl_lr3e6_20261127/train/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] analyze rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze.log"; exit 1; fi

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; weights at $NEW"
