#!/bin/bash
# Re-run the bal_joint4 held-out KL evaluation on prompt-disjoint data.
#
# The old "held-out" set (selected_repl_64.json) reused the 16 training
# queries; per-query contamination.  Following the redo protocol from the
# colab-deepseek-entropy branch (a101093), this evaluates on:
#   1. restdisjoint16 : 16 unseen queries sampled from train_rest.parquet
#                       (complement of the OPD-5120 split), 4 base rollouts
#                       each = 64 trajectories / ~121k positions;
#   2. bench-student  : base-student rollouts on aime24/aime25/amc23 eval
#                       questions (all questions, n=4 each = 400 traj),
#                       mirroring the existing teacher_eval track.
# Neither set shares a prompt (or trajectory) with fixed-pool training.
#
# Results (never overwrite the old files):
#   eval/holdout_restdisjoint.json + eval/bench_student_kl.json
#   eval/holdout_disjoint_summary.md

set -uo pipefail
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
DATA=/root/autodl-tmp/models/datasets/grpo_processed
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
ROOT=$REPO/outputs/bal_joint4_20261129
EV=$ROOT/eval
LOG=$REPO/outputs/logs/holdout_restdisjoint_20261209
REST=$REPO/outputs/holdout_restdisjoint_20261209
BENCH=$REPO/outputs/holdout_bench_student_20261209
ARMS=(hh_rkl hh_fkl hl_rkl hl_fkl lh_rkl lh_fkl ll_rkl ll_fkl)
mkdir -p "$LOG" "$EV" "$BENCH"

MODELS="base=$BASE"
for a in "${ARMS[@]}"; do MODELS+=" $a=$ROOT/$a/train/step_0200"; done

echo "[$(date '+%F %T')] 1) collect bench-student rollouts (aime24/aime25/amc23, n=4/question)"
declare -A NQ=([aime24]=30 [aime25]=30 [amc23]=40)
for b in aime24 aime25 amc23; do
  if [ -s "$BENCH/$b/rollouts.jsonl" ]; then
    echo "  reuse $BENCH/$b/rollouts.jsonl"
  else
    "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
      --parquet "$DATA/val_$b.parquet" --n-queries "${NQ[$b]}" --n-samples 4 \
      --out-dir "$BENCH/$b" > "$LOG/collect_$b.log" 2>&1
    echo "  $b rc=$? $(grep -o 'rollouts .*saved' "$LOG/collect_$b.log" | head -1)"
  fi
  ln -sf "$b/rollouts.jsonl" "$BENCH/$b.jsonl"
done

echo "[$(date '+%F %T')] 2) held-out KL on restdisjoint16 (base + 8 arms, one process)"
if [ ! -s "$EV/holdout_restdisjoint.json" ]; then
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json" \
    --models $MODELS --device cuda --chunk 64 \
    --out "$EV/holdout_restdisjoint.json" > "$LOG/eval_restdisjoint.log" 2>&1
  echo "  restdisjoint rc=$?"
else
  echo "  reuse $EV/holdout_restdisjoint.json"
fi

echo "[$(date '+%F %T')] 3) held-out KL on bench-student rollouts (base + 8 arms)"
if [ ! -s "$EV/bench_student_kl.json" ]; then
  "$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
    --data-glob "$BENCH/*.jsonl" --max-response 7168 \
    --models $MODELS --device cuda --chunk 64 \
    --out "$EV/bench_student_kl.json" > "$LOG/eval_benchstudent.log" 2>&1
  rc=$?
  echo "  bench-student rc=$rc"
  if [ $rc -ne 0 ]; then
    echo "  combined run failed (likely OOM) -> per-arm fallback"
    for a in "${ARMS[@]}"; do
      "$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
        --data-glob "$BENCH/*.jsonl" --max-response 7168 \
        --models base="$BASE" "$a=$ROOT/$a/train/step_0200" \
        --device cuda --chunk 64 \
        --out "$EV/per_arm/benchstudent_$a.json" \
        > "$LOG/eval_benchstudent_$a.log" 2>&1
      echo "    $a rc=$?"
    done
  fi
else
  echo "  reuse $EV/bench_student_kl.json"
fi

echo "[$(date '+%F %T')] 4) summary"
"$PY" -I "$REPO/scripts/analysis/summarize_holdout_disjoint.py" \
  --eval-dir "$EV" > "$LOG/summary.log" 2>&1
echo "  summary rc=$?"
touch "$LOG/DONE"
echo "[$(date '+%F %T')] DONE"
