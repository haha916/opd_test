#!/bin/bash
# Round 4: sum-loss arm (user 2026-12-03) — every one of the SAME 760
# positions gets BOTH divergences: --loss rkl_fkl (fkl_alpha=1.0),
# i.e. loss_pos = RKL + FKL per position.
#
# Clean contrasts after the 10-arm merge:
#   sum_rkl_fkl - double_fkl : adding RKL everywhere on top of all-FKL
#   sum_rkl_fkl - reverse    : vs the 380-RKL flipped assignment
#   sum_rkl_fkl - lh_rule    : vs the 190-RKL p_T rule
# Confound: mean loss ~5.0 (vs double_fkl 2.73) -> stronger gradients at the
# same lr/steps; the analyzer's loss-scale table lists it per arm.
#
# Disk guard: refuses to start if /root/autodl-tmp has < REQUIRE_GB free,
# because the checkpoint needs ~3.4 GB and round 3 leaves ~3.6 GB.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$SCRIPT_DIR}
PARENT_DIR=${PARENT_DIR:-$REPO/tasks/lh_rand_ctrl_20261203}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$REPO/tasks/mixed_loss_3arm_20261202/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$REPO/tasks/mixed_loss_3arm_20261202/selected_repl_64.json}
POSITIONS=${POSITIONS:-$PARENT_DIR/positions_lh_rand.npz}
POOL_POS=${POOL_POS:-$REPO/tasks/mixed_loss_3arm_20261202/pool_positions.npz}
COMMON_FLAG=${COMMON_FLAG:-mix_common_760}

ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
LOG=${LOG:-$REPO/outputs/logs/sum_rkl_fkl_20261203}
DOWNSTREAM_OUT=${DOWNSTREAM_OUT:-$REPO/outputs/downstream_eval_20261203}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py
ANALYZE=$REPO/scripts/analysis/analyze_mixed_loss_3arm.py
LL_STRATA=$REPO/scripts/analysis/analyze_ll_strata.py
EVAL_BENCH=$REPO/scripts/eval/eval_ckpt_bench.py
PER_PROBLEM=$REPO/scripts/analysis/analyze_downstream_per_problem.py

NAME=sum_rkl_fkl
ALL_ARMS=( benefit reverse half double_fkl lh_rule lh_rule_rev \
           lh_rand_s1 lh_rand_s2 lh_rand_s3 sum_rkl_fkl )
DOWN_ARMS=( sum_rkl_fkl )
STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
DATA_DIR=${DATA_DIR:-/root/autodl-tmp/models/datasets/eval_processed/boxed}
BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc23"}
N=${N:-8}
MAX_TOKENS=${MAX_TOKENS:-12288}
REQUIRE_GB=${REQUIRE_GB:-4.5}

mkdir -p "$ROOT/eval/per_arm" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- guard ----
AVAIL_BYTES=$(df --output=avail -B1 /root/autodl-tmp | tail -1 | tr -d ' ')
AVAIL_GB=$(python3 -c "print(f'{${AVAIL_BYTES}/1024**3:.1f}')")
log "disk avail: ${AVAIL_GB}GB (require ${REQUIRE_GB}GB)"
if ! python3 -c "import sys; sys.exit(0 if ${AVAIL_BYTES} >= float('${REQUIRE_GB}')*1024**3 else 1)"; then
  log "DISK GUARD: only ${AVAIL_GB}GB free, need ${REQUIRE_GB}GB for the checkpoint + evals."
  log "Delete one old weight (e.g. one of the joint4 singles, 3.3GB each,"
  log "eval npz stay) or set REQUIRE_GB lower, then rerun."
  exit 20
fi

log "SUM_RF REPO=$REPO ROOT=$ROOT NAME=$NAME"

# ---------------------------------------------------------------- train ----
out=$ROOT/$NAME/train
if [ -f "$out/step_0200/model.safetensors" ] || [ -f "$out/step_0200/pytorch_model.bin" ]; then
  log "SKIP train $NAME (checkpoint exists)"
else
  log "TRAIN $NAME loss=rkl_fkl fkl_alpha=1.0"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$COMMON_FLAG" \
    --loss rkl_fkl --fkl-alpha 1.0 \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$out" > "$LOG/${NAME}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$out/step_0200" ]; then
    log "TRAIN FAILED $NAME rc=$rc"; tail -40 "$LOG/${NAME}_train.log"; exit 4
  fi
  log "TRAIN DONE $NAME"
fi

# ----------------------------------------------------------------- eval ----
PER=$ROOT/eval/per_arm
ckpt=$ROOT/$NAME/train/step_0200
run_eval() {
  local tag=$1 out_f=$2 logf=$3; shift 3
  if [ -s "$out_f" ]; then log "SKIP $tag (exists)"; return 0; fi
  log "EVAL $tag"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out_f" ]; then
    log "EVAL FAILED $tag rc=$rc"; tail -40 "$logf"; return 1
  fi
  log "DONE $tag"
}

run_eval pool "$PER/pool_${NAME}.npz" "$LOG/pool_${NAME}.log" \
  "$PY" -I "$EVAL_POOL" \
  --data "$DATA" --selected "$SELECTED_TRAIN" \
  --positions-npz "$POOL_POS" --models "base=$BASE" "$NAME=$ckpt" \
  --teacher-path "$TEACHER" --device cuda \
  --max-response 7168 --segment 2048 --chunk 128 \
  --out "$PER/pool_${NAME}.npz" || exit 6

run_eval holdout "$PER/holdout_${NAME}.json" "$LOG/holdout_${NAME}.log" \
  "$PY" -I "$EVAL_HOLDOUT" \
  --data "$DATA" --selected "$SELECTED_HELDOUT" \
  --models "base=$BASE" "$NAME=$ckpt" --teacher-path "$TEACHER" \
  --device cuda --chunk 64 \
  --out "$PER/holdout_${NAME}.json" || exit 6

run_eval holdout_pos "$PER/holdout_pos_${NAME}.npz" "$LOG/holdout_pos_${NAME}.log" \
  "$PY" -I "$EVAL_HOLDOUT_POS" \
  --data "$DATA" --selected "$SELECTED_HELDOUT" \
  --models "base=$BASE" "$NAME=$ckpt" --teacher-path "$TEACHER" \
  --device cuda --chunk 128 \
  --out "$PER/holdout_pos_${NAME}.npz" || exit 6

run_eval teacher "$PER/teacher_eval_${NAME}.json" "$LOG/teacher_eval_${NAME}.log" \
  "$PY" -I "$EVAL_TEACHER" \
  --models "base=$BASE" "$NAME=$ckpt" --teacher-path "$TEACHER" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$PER/teacher_eval_${NAME}.json" || exit 6

run_eval teacher_pos "$PER/teacher_pos_${NAME}.npz" "$LOG/teacher_pos_${NAME}.log" \
  "$PY" -I "$EVAL_TEACHER_POS" \
  --models "base=$BASE" "$NAME=$ckpt" --teacher-path "$TEACHER" \
  --device cuda --max-response 16384 \
  --out "$PER/teacher_pos_${NAME}.npz" || exit 6

# ---------------------------------------------------------------- merge ----
log "MERGE per-arm eval outputs (${#ALL_ARMS[@]} arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" \
  --arms "${ALL_ARMS[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals_10arm.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/merge_evals_10arm.log"; exit 7; fi

# --------------------------------------------------------------- analyze ---
log "ANALYZE mixed-loss 10 arms"
"$PY" -I "$ANALYZE" \
  --root "$ROOT" --task-dir "$TASK_DIR" \
  --joint4-root "$REPO/outputs/bal_joint4_20261129" \
  --extra-arms lh_rand_s1 lh_rand_s2 lh_rand_s3 sum_rkl_fkl \
  --out-dir "$ROOT/analysis" > "$LOG/analyze_mixed_10arm.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze_mixed_10arm.log"; exit 8; fi

for b in double_fkl reverse lh_rule; do
  run_eval "ll_strata $NAME vs $b" "$ROOT/ll_strata_${NAME}_${b}/REPORT_zh.md" \
    "$LOG/ll_strata_${NAME}_${b}.log" \
    "$PY" -I "$LL_STRATA" \
    --pool-eval "$ROOT/eval/pool_position_kl.npz" \
    --pool-features "$ROOT/eval/pool_base_features.npz" \
    --heldout-eval "$ROOT/eval/holdout_position_kl.npz" \
    --teacher-eval "$ROOT/eval/teacher_position_kl.npz" \
    --arm-a "$NAME" --arm-b "$b" \
    --out-dir "$ROOT/ll_strata_${NAME}_${b}" || exit 9
done

# ------------------------------------------------------ downstream eval ----
for arm in "${DOWN_ARMS[@]}"; do
  out=$DOWNSTREAM_OUT/$arm
  if [ -s "$out/all_summary.json" ]; then log "SKIP downstream $arm"; continue; fi
  log "DOWNSTREAM $arm"
  "$PY" -I "$EVAL_BENCH" \
    --model-path "$ROOT/$arm/train/step_0200" --tokenizer-path "$BASE" --tag "$arm" \
    --benchmarks $BENCHMARKS --data-dir "$DATA_DIR" \
    --n "$N" --max-tokens "$MAX_TOKENS" \
    --temperature 1.0 --top-p 1.0 \
    --out-dir "$out" > "$LOG/downstream_${arm}.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out/all_summary.json" ]; then
    log "DOWNSTREAM FAILED $arm rc=$rc"; tail -40 "$LOG/downstream_${arm}.log"; exit 11
  fi
  log "DONE downstream $arm"
done

log "AGGREGATE downstream results (9 arms)"
"$PY" -I - <<PYEOF > "$LOG/aggregate_downstream.log" 2>&1
import csv, json
from pathlib import Path
arms = ["base", "reverse", "double_fkl", "lh_rule", "lh_rule_rev",
        "lh_rand_s1", "lh_rand_s2", "lh_rand_s3", "sum_rkl_fkl"]
out = Path("$DOWNSTREAM_OUT")
rows = []
for a in arms:
    p = out / a / "all_summary.json"
    if not p.exists():
        continue
    d = json.load(open(p))
    row = {"arm": a, "macro_acc": d["macro_acc_mean"],
           "macro_pass_n": d["macro_pass_n"]}
    for b, m in d["per_bench"].items():
        row[b + "_acc"] = m["acc_mean"]
        row[b + "_pass_n"] = m["pass_n"]
    rows.append(row)
keys = list(rows[0].keys())
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
    for r in rows: w.writerow(r)
benches = ["aime24", "aime25", "amc23"]
lines = ["| arm | macro acc@n | macro pass@n | " + " | ".join(f"{b} acc" for b in benches) + " |",
         "|---|---:|---:|" + "---:|" * len(benches)]
for r in rows:
    lines.append(f"| {r['arm']} | {r['macro_acc']:.4f} | {r['macro_pass_n']:.4f} | "
                 + " | ".join(f"{r[b+'_acc']:.4f}" for b in benches) + " |")
(out / "SUMMARY_zh.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PYEOF
rc=$?
log "AGGREGATE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/aggregate_downstream.log"; exit 12; fi

log "PER-PROBLEM paired analysis (9 arms)"
"$PY" -I "$PER_PROBLEM" \
  --downstream-dir "$DOWNSTREAM_OUT" \
  --arms base reverse double_fkl lh_rule lh_rule_rev \
         lh_rand_s1 lh_rand_s2 lh_rand_s3 sum_rkl_fkl \
  --out-dir "$DOWNSTREAM_OUT/per_problem" \
  > "$LOG/per_problem.log" 2>&1
rc=$?
log "PER-PROBLEM rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/per_problem.log"; exit 13; fi

touch "$ROOT/QUEUE_DONE_SUM_RF"
log "SUM_RF DONE: $ROOT/QUEUE_DONE_SUM_RF"
