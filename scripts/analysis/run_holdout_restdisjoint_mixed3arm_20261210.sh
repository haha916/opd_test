#!/bin/bash
# Prompt-disjoint held-out KL re-eval for the mixed_loss_3arm_20261202 arms.
#
# Same redo protocol as run_holdout_restdisjoint_fkldom_20261210.sh: the old
# held-out set (selected_repl64) reused the 16 fixed-pool training queries, so
# query-level contamination inflated the reductions.  Evaluate on:
#   1. restdisjoint16 : 16 unseen queries sampled from train_rest.parquet
#                       (complement of the OPD-5120 split), 4 base rollouts
#                       each = 64 trajectories;
#   2. bench-student  : base-student rollouts on aime24/aime25/amc23 eval
#                       questions (n=4 each = 400 traj).
# Neither set shares a prompt (or trajectory) with fixed-pool training.
#
# Six arms still have step_0200 weights on this mirror (benefit / half /
# lh_rand_s2 / lh_rand_s3 were deleted to free disk).
#
# Memory: teacher + 5 students per group would be ~27GB; split into two
# groups (base+4 / base+2) and merge the JSONs afterwards.
#
# Results (never overwrite the old files):
#   eval_heldout_redo_20261210/holdout_restdisjoint.json
#   eval_heldout_redo_20261210/bench_student_kl.json
#   eval_heldout_redo_20261210/holdout_disjoint_summary.md

set -uo pipefail
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
DATA=/root/autodl-tmp/models/datasets/grpo_processed
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
ROOT=$REPO/outputs/mixed_loss_3arm_20261202
EV=$ROOT/eval_heldout_redo_20261210
LOG=$REPO/outputs/logs/holdout_restdisjoint_mixed3arm_20261210
REST=$REPO/outputs/holdout_restdisjoint_mixed3arm_20261210
BENCH=$REPO/outputs/holdout_bench_student_mixed3arm_20261210
G1=(double_fkl sum_rkl_fkl lh_rand_s1 reverse)
G2=(lh_rule lh_rule_rev)
ARMS=(double_fkl sum_rkl_fkl lh_rand_s1 reverse lh_rule lh_rule_rev)
mkdir -p "$LOG" "$EV" "$BENCH"

merge_groups() {  # <group1.json> <group2.json> <out.json>
  "$PY" -I - "$1" "$2" "$3" <<'EOF'
import json, sys
g1, g2 = (json.load(open(p)) for p in sys.argv[1:3])
out = sys.argv[3]
models = dict(g2["models"]); models.update(g1["models"])
g1["models"] = models
g1["groups"] = [g1.get("heldout"), g2.get("heldout")]
json.dump(g1, open(out, "w"), indent=2, ensure_ascii=False)
print("merged ->", out, "models:", sorted(models))
EOF
}

echo "[$(date '+%F %T')] 1) build prompt-disjoint holdout queries (train_rest, seed 0)"
if [ ! -s "$REST/holdout_queries.json" ]; then
  "$PY" -I "$REPO/scripts/analysis/build_holdout_queries.py" \
    --rest-parquet "$DATA/train_rest.parquet" \
    --opd-parquet "$DATA/train_opd_5120.parquet" \
    --tokenizer-path "$BASE" \
    --n 16 --seed 0 \
    --out "$REST/holdout_queries.json" > "$LOG/build_queries.log" 2>&1
  echo "  build rc=$? $(tail -1 "$LOG/build_queries.log")"
else
  echo "  reuse $REST/holdout_queries.json"
fi

echo "[$(date '+%F %T')] 2) collect restdisjoint16 rollouts (base student, n=4/query)"
if [ ! -s "$REST/rollouts.jsonl" ] || [ ! -s "$REST/selected_64.json" ]; then
  "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
    --queries-json "$REST/holdout_queries.json" --n-samples 4 \
    --out-dir "$REST" > "$LOG/collect_rest.log" 2>&1
  echo "  restdisjoint collect rc=$?"
else
  echo "  reuse $REST/rollouts.jsonl"
fi

echo "[$(date '+%F %T')] 3) collect bench-student rollouts (aime24/aime25/amc23, n=4/question)"
declare -A NQ=([aime24]=30 [aime25]=30 [amc23]=40)
for b in aime24 aime25 amc23; do
  if [ -s "$BENCH/$b/rollouts.jsonl" ]; then
    echo "  reuse $BENCH/$b/rollouts.jsonl"
  else
    "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
      --parquet "$DATA/val_$b.parquet" --n-queries "${NQ[$b]}" --n-samples 4 \
      --out-dir "$BENCH/$b" > "$LOG/collect_$b.log" 2>&1
    echo "  $b rc=$?"
  fi
  ln -sf "$b/rollouts.jsonl" "$BENCH/$b.jsonl"
done

echo "[$(date '+%F %T')] 4) held-out KL on restdisjoint16 (two groups + merge)"
if [ ! -s "$EV/holdout_restdisjoint.json" ]; then
  MODELS_G1="base=$BASE"
  for a in "${G1[@]}"; do MODELS_G1+=" $a=$ROOT/$a/train/step_0200"; done
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json" \
    --models $MODELS_G1 --device cuda --chunk 64 \
    --out "$EV/holdout_restdisjoint_g1.json" > "$LOG/eval_restdisjoint_g1.log" 2>&1
  echo "  restdisjoint g1 rc=$?"
  MODELS_G2="base=$BASE"
  for a in "${G2[@]}"; do MODELS_G2+=" $a=$ROOT/$a/train/step_0200"; done
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json" \
    --models $MODELS_G2 --device cuda --chunk 64 \
    --out "$EV/holdout_restdisjoint_g2.json" > "$LOG/eval_restdisjoint_g2.log" 2>&1
  echo "  restdisjoint g2 rc=$?"
  merge_groups "$EV/holdout_restdisjoint_g1.json" \
               "$EV/holdout_restdisjoint_g2.json" \
               "$EV/holdout_restdisjoint.json"
else
  echo "  reuse $EV/holdout_restdisjoint.json"
fi

echo "[$(date '+%F %T')] 5) held-out KL on bench-student rollouts (two groups + merge)"
if [ ! -s "$EV/bench_student_kl.json" ]; then
  MODELS_G1="base=$BASE"
  for a in "${G1[@]}"; do MODELS_G1+=" $a=$ROOT/$a/train/step_0200"; done
  "$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
    --data-glob "$BENCH/*.jsonl" --max-response 7168 \
    --models $MODELS_G1 --device cuda --chunk 64 \
    --out "$EV/bench_student_g1.json" > "$LOG/eval_benchstudent_g1.log" 2>&1
  echo "  bench-student g1 rc=$?"
  MODELS_G2="base=$BASE"
  for a in "${G2[@]}"; do MODELS_G2+=" $a=$ROOT/$a/train/step_0200"; done
  "$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
    --data-glob "$BENCH/*.jsonl" --max-response 7168 \
    --models $MODELS_G2 --device cuda --chunk 64 \
    --out "$EV/bench_student_g2.json" > "$LOG/eval_benchstudent_g2.log" 2>&1
  echo "  bench-student g2 rc=$?"
  merge_groups "$EV/bench_student_g1.json" \
               "$EV/bench_student_g2.json" \
               "$EV/bench_student_kl.json"
else
  echo "  reuse $EV/bench_student_kl.json"
fi

echo "[$(date '+%F %T')] 6) summary"
"$PY" -I "$REPO/scripts/analysis/summarize_holdout_disjoint_mixed3arm.py" \
  --eval-dir "$EV" --old-eval-dir "$ROOT/eval" > "$LOG/summary.log" 2>&1
echo "  summary rc=$?"
touch "$LOG/DONE"
echo "[$(date '+%F %T')] DONE"
