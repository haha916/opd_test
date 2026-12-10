#!/bin/bash
# Problem-disjoint held-out (bench-pool) quadrant/entropy analysis for the
# mixed_loss_3arm_20261202 six arms — same protocol as heldout_bench_fkldom_20261210.
#
# Pool: the SAME 16 eval-benchmark problems as the fkldom redo (queries.json
# copied from opd_test main results/heldout_bench_fkldom_20261210/), fresh
# base-student rollouts (64/query) -> teacher logp -> select 4/query = 64 trajs.
# Then: aggregate RKL/FKL/JSD (2 groups, merged) + per-position RKL/FKL/entropy
# (3 GPU groups of base+2 arms) + base-entropy-quadrant tables.
#
# Memory: per-position eval keeps every student's segment logits live, so
# base+2 arms per group (proven on the fkldom mirror).

set -uo pipefail
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
ROOT=$REPO/outputs/mixed_loss_3arm_20261202
OUT=$REPO/outputs/heldout_bench_mixed3arm_20261210
LOG=$REPO/outputs/logs/heldout_bench_mixed3arm_20261210
QSRC=/root/autodl-tmp/opd_test/results/heldout_bench_fkldom_20261210/queries.json
G1=(double_fkl sum_rkl_fkl)
G2=(lh_rand_s1 reverse)
G3=(lh_rule lh_rule_rev)
ARMS=(double_fkl sum_rkl_fkl lh_rand_s1 reverse lh_rule lh_rule_rev)
mkdir -p "$OUT/eval" "$LOG"

echo "[$(date '+%F %T')] 0) reuse the fkldom redo queries.json (identical 16 problems)"
if [ ! -s "$OUT/queries.json" ]; then
  cp "$QSRC" "$OUT/queries.json" 2>"$LOG/restore_queries.log" \
    || { echo "copy FAILED (missing $QSRC?)"; exit 1; }
fi
"$PY" -I -c "import json;q=json.load(open('$OUT/queries.json'));print('  queries:',len(q))"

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

echo "[$(date '+%F %T')] 2) aggregate RKL/FKL/JSD (two groups + merge)"
if [ ! -s "$OUT/eval/group_mixed3arm.json" ]; then
  for gi in 1 2 3; do
    GVAR="G$gi"; eval "GRP=(\"\${$GVAR[@]}\")"
    MODELS="base=$BASE"
    for a in "${GRP[@]}"; do MODELS+=" $a=$ROOT/$a/train/step_0200"; done
    if [ ! -s "$OUT/eval/group_g$gi.json" ]; then
      "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
        --data "$OUT/teacher_logp.jsonl" --selected "$SELECTED" \
        --models $MODELS --device cuda --chunk 64 \
        --out "$OUT/eval/group_g$gi.json" > "$LOG/eval_group_g$gi.log" 2>&1
      echo "  group g$gi rc=$?"
    else
      echo "  reuse group_g$gi.json"
    fi
  done
  "$PY" -I - "$OUT/eval/group_g1.json" "$OUT/eval/group_g2.json" "$OUT/eval/group_g3.json" "$OUT/eval/group_mixed3arm.json" <<'EOF'
import json, sys
paths = sys.argv[1:4]
outp = sys.argv[4]
docs = [json.load(open(p)) for p in paths]
models = {}
for d in docs:
    models.update(d["models"])
docs[0]["models"] = models
docs[0]["groups"] = [d.get("heldout") for d in docs]
json.dump(docs[0], open(outp, "w"), indent=2, ensure_ascii=False)
print("merged ->", outp, "models:", sorted(models))
EOF
else
  echo "  reuse group_mixed3arm.json"
fi

echo "[$(date '+%F %T')] 3) per-position RKL/FKL/entropy (3 groups of base+2 arms)"
for gi in 1 2 3; do
  GVAR="G$gi"; eval "GRP=(\"\${$GVAR[@]}\")"
  if [ -s "$OUT/eval/positions_g$gi.npz" ]; then
    echo "  reuse positions_g$gi.npz"
    continue
  fi
  ARGS="base=$BASE"
  for a in "${GRP[@]}"; do ARGS+=" $a=$ROOT/$a/train/step_0200"; done
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_bench_position.py" \
    --data "$OUT/teacher_logp.jsonl" --selected "$SELECTED" \
    --models $ARGS \
    --out "$OUT/eval/positions_g$gi.npz" > "$LOG/positions_g$gi.log" 2>&1
  echo "  g$gi rc=$?"
done

echo "[$(date '+%F %T')] 4) quadrant tables"
"$PY" -I "$REPO/scripts/analysis/analyze_holdout_bench_quadrants.py" \
  --positions $OUT/eval/positions_g{1,2,3}.npz \
  --models "${ARMS[@]}" \
  --out "$OUT/QUADRANTS_zh.md" > "$LOG/quadrants.log" 2>&1
echo "  quadrants rc=$?"
touch "$LOG/DONE"
echo "[$(date '+%F %T')] DONE"
