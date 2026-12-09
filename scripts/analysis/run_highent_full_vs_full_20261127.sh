#!/bin/bash
# After the entropy>=0.5 full arm (full05) has been trained and evaluated,
# train and evaluate the entropy>=1.0 full arm (full10, 4,480 positions).
#
#   1) train full10: RKL, 200 steps, lr=3e-6, seed 0
#   2) per-position RKL/FKL on the 64-trajectory training pool
#   3) held-out RKL/FKL on repl64 and teacher-generated benchmark trajectories
#   4) compare full05 vs full10 and write a Chinese report
#
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
FULL05=$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/step_0200
FULL10_ROOT=$REPO/outputs/highent1_full_rkl_lr3e6_20261127/train
FULL10=$FULL10_ROOT/step_0200
POS=$REPO/outputs/highent1_20261127/positions.npz
CMP=$REPO/outputs/highent1_full_vs_full_20261127
LOG=$REPO/outputs/logs/highent1_full_vs_full_20261127
CUR_DONE=$REPO/outputs/highbb_full_vs_partial_20261127/QUEUE_DONE
mkdir -p "$FULL10_ROOT" "$CMP/eval" "$LOG"

echo "[$(date '+%F %T')] waiting for current full05 eval ($CUR_DONE)"
start=$(date +%s)
while [ ! -f "$CUR_DONE" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 28800 ]; then
    echo "[$(date '+%F %T')] timeout waiting for current eval"; exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] current eval done; starting full10"

if [ ! -d "$FULL05" ]; then
  echo "[$(date '+%F %T')] missing full05 checkpoint: $FULL05"; exit 2
fi
if [ ! -f "$POS" ]; then
  echo "[$(date '+%F %T')] missing mask: $POS"; exit 2
fi
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%F %T')] no GPU"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 4 ]; then
  echo "[$(date '+%F %T')] only ${avail}G free on /root/autodl-tmp; abort"; exit 2
fi

echo "[$(date '+%F %T')] TRAIN full10 (entropy>=1.0, 4,480 positions)"
"$PY" -I "$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py" \
  --positions-npz "$POS" --flag high_entropy_1p0 --loss rkl \
  --steps 200 --lr 3e-6 --out-dir "$FULL10_ROOT" \
  > "$LOG/full10_train.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] full10 train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$FULL10" ]; then
  echo "full10 training failed"; tail -40 "$LOG/full10_train.log"; exit 1
fi

echo "[$(date '+%F %T')] EVAL per-position pool RKL/FKL"
"$PY" -I "$REPO/scripts/analysis/eval_pool_position_kl.py" \
  --positions-npz "$POS" \
  --models base="$BASE" full05="$FULL05" full10="$FULL10" \
  --device cuda --max-response 7168 --segment 2048 --chunk 128 \
  --out "$CMP/eval/pool_position_kl.npz" \
  > "$LOG/eval_pool_position.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] pool eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_pool_position.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out repl64"
"$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --models base="$BASE" full05="$FULL05" full10="$FULL10" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" \
  > "$LOG/eval_repl64.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] repl64 eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_repl64.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out teacher-generated benchmark set"
"$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --models base="$BASE" full05="$FULL05" full10="$FULL10" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" \
  > "$LOG/eval_teacher.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] teacher eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_teacher.log"; exit 1; fi

echo "[$(date '+%F %T')] ANALYZE full05 vs full10"
"$PY" -I "$REPO/scripts/analysis/analyze_highent_full_vs_full.py" \
  --position-kl "$CMP/eval/pool_position_kl.npz" \
  --positions-npz "$POS" \
  --full05-metrics "$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl" \
  --full10-metrics "$FULL10_ROOT/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] analyze rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze.log"; exit 1; fi

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; full10 weights at $FULL10"
