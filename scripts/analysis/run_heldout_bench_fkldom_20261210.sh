#!/bin/bash
# Problem-disjoint held-out (bench-pool) quadrant/entropy analysis for the
# fkl_rkl_dom_20261201 four arms — same protocol as heldout_bench_20261209.
#
# Pool: the SAME 16 eval-benchmark problems as yesterday (queries.json
# restored from the bench-heldout-20261209 branch), fresh base-student
# rollouts (64/query) -> teacher logp -> select 4/query = 64 trajs.
# Then: aggregate RKL/FKL/JSD (base+4 arms) + per-position RKL/FKL/entropy
# (2 GPU groups) + base-entropy-quadrant tables.

set -uo pipefail
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
ROOT=$REPO/outputs/fkl_rkl_dom_20261201
OUT=$REPO/outputs/heldout_bench_fkldom_20261210
LOG=$REPO/outputs/logs/heldout_bench_fkldom_20261210
ARMS=(fkldom_rkl fkldom_fkl rkldom_rkl rkldom_fkl)
mkdir -p "$OUT/eval" "$LOG"

echo "[$(date '+%F %T')] 0) restore yesterday's queries.json (identical problems)"
if [ ! -s "$OUT/queries.json" ]; then
  git -C /root/opd_test_fkl show opd_test/bench-heldout-20261209:results/heldout_bench_20261209/queries.json \
    > "$OUT/queries.json" 2>"$LOG/restore_queries.log" || { echo "restore FAILED"; exit 1; }
fi
python3 -c "import json;q=json.load(open('$OUT/queries.json'));print('  queries:',len(q))"

echo "[$(date '+%F %T')] 1) build pool: rollouts -> teacher logp -> select"
"$PY" -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" \
  --stage rollouts --out-dir "$OUT" > "$LOG/pool_rollouts.log" 2>&1
echo "  rollouts rc=$?"
"$PY" -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" \
  --stage teacher --out-dir "$OUT" > "$LOG/pool_teacher.log" 2>&1
echo "  teacher rc=$?"
"$PY" -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" \
  --stage select --out-dir "$OUT" > "$LOG/pool_select.log" 2>&1
echo "  select rc=$?"
SELECTED=$(ls "$OUT"/heldout_selected_*.json | head -1)
echo "  selected: $SELECTED"

MODELS="base=$BASE"
for a in "${ARMS[@]}"; do MODELS+=" $a=$ROOT/$a/train/step_0200"; done

echo "[$(date '+%F %T')] 2) aggregate RKL/FKL/JSD (base + 4 arms, one process)"
if [ ! -s "$OUT/eval/group_fkldom.json" ]; then
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$OUT/teacher_logp.jsonl" --selected "$SELECTED" \
    --models $MODELS --device cuda --chunk 64 \
    --out "$OUT/eval/group_fkldom.json" > "$LOG/eval_group.log" 2>&1
  echo "  group rc=$?"
else
  echo "  reuse group_fkldom.json"
fi

echo "[$(date '+%F %T')] 3) per-position RKL/FKL/entropy (2 groups of base+2 arms)"
if [ ! -s "$OUT/eval/positions_g1.npz" ]; then
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_bench_position.py" \
    --data "$OUT/teacher_logp.jsonl" --selected "$SELECTED" \
    --models base="$BASE" fkldom_rkl="$ROOT/fkldom_rkl/train/step_0200" fkldom_fkl="$ROOT/fkldom_fkl/train/step_0200" \
    --out "$OUT/eval/positions_g1.npz" > "$LOG/positions_g1.log" 2>&1
  echo "  g1 rc=$?"
fi
if [ ! -s "$OUT/eval/positions_g2.npz" ]; then
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_bench_position.py" \
    --data "$OUT/teacher_logp.jsonl" --selected "$SELECTED" \
    --models base="$BASE" rkldom_rkl="$ROOT/rkldom_rkl/train/step_0200" rkldom_fkl="$ROOT/rkldom_fkl/train/step_0200" \
    --out "$OUT/eval/positions_g2.npz" > "$LOG/positions_g2.log" 2>&1
  echo "  g2 rc=$?"
fi

echo "[$(date '+%F %T')] 4) quadrant tables"
"$PY" -I "$REPO/scripts/analysis/analyze_holdout_bench_quadrants.py" \
  --positions "$OUT/eval/positions_g1.npz" "$OUT/eval/positions_g2.npz" \
  --models base fkldom_rkl fkldom_fkl rkldom_rkl rkldom_fkl \
  --out "$OUT/QUADRANTS_zh.md" > "$LOG/quadrants.log" 2>&1
echo "  quadrants rc=$?"
touch "$LOG/DONE"
echo "[$(date '+%F %T')] DONE"
