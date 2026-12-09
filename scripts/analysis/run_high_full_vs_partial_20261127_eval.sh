#!/bin/bash
# Evaluate the full-coverage high-H_S/high-H_T/high-RKL RKL arm against the
# existing partial-coverage bb3600 RKL arm (lr=3e-6, 200 steps, seed 0).
#
#   1) per-position RKL/FKL on the exact 64-trajectory training pool
#   2) held-out RKL/FKL on 64 fixed repl trajectories (not used in training)
#   3) held-out RKL/FKL on teacher-generated aime24/aime25/amc23 trajectories
#   4) decomposition + Chinese report
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
FULL=$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/step_0200
PART=$REPO/outputs/bb3600_rkl_lr3e6_20261126/train/step_0200
POS=$REPO/outputs/shape_arms_20261116/positions_bb3600.npz
CMP=$REPO/outputs/highbb_full_vs_partial_20261127
LOG=$REPO/outputs/logs/highbb_full_vs_partial_20261127
mkdir -p "$CMP/eval" "$LOG"

if [ ! -d "$FULL" ]; then
  echo "[$(date '+%F %T')] missing full checkpoint: $FULL"; exit 2
fi
if [ ! -d "$PART" ]; then
  echo "[$(date '+%F %T')] missing partial checkpoint: $PART"; exit 2
fi
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%F %T')] no GPU"; exit 3
fi

echo "[$(date '+%F %T')] EVAL per-position pool RKL/FKL"
"$PY" -I "$REPO/scripts/analysis/eval_pool_position_kl.py" \
  --positions-npz "$POS" \
  --models base="$BASE" full="$FULL" partial="$PART" \
  --device cuda --max-response 7168 --segment 2048 --chunk 128 \
  --out "$CMP/eval/pool_position_kl.npz" \
  > "$LOG/eval_pool_position.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] pool eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_pool_position.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out repl64"
"$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --models base="$BASE" full="$FULL" partial="$PART" \
  --device cuda --chunk 64 \
  --out "$CMP/eval/holdout_repl64.json" \
  > "$LOG/eval_repl64.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] repl64 eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_repl64.log"; exit 1; fi

echo "[$(date '+%F %T')] EVAL held-out teacher-generated benchmark set"
"$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --models base="$BASE" full="$FULL" partial="$PART" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$CMP/eval/teacher_eval_kl.json" \
  > "$LOG/eval_teacher.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] teacher eval rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/eval_teacher.log"; exit 1; fi

echo "[$(date '+%F %T')] ANALYZE"
"$PY" -I "$REPO/scripts/analysis/analyze_high_full_vs_partial.py" \
  --position-kl "$CMP/eval/pool_position_kl.npz" \
  --positions-npz "$POS" \
  --full-metrics "$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl" \
  --partial-metrics "$REPO/outputs/bb3600_rkl_lr3e6_20261126/train/metrics.jsonl" \
  --repl64 "$CMP/eval/holdout_repl64.json" \
  --teacher-eval "$CMP/eval/teacher_eval_kl.json" \
  --out-dir "$CMP" > "$LOG/analyze.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] analyze rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze.log"; exit 1; fi

touch "$CMP/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; weights kept at $FULL"
