#!/bin/bash
# Round 3: LH random control (user plan 2026-12-03, item 1).
#
# HL is fixed to FKL on the same 380 positions as lh_rule / lh_rule_rev;
# each arm assigns RKL to a random 190 of the SAME 380 LH positions:
#   lh_rand_s1/s2/s3 : mask seeds 20261204/05/06 (3 independent masks)
# Every arm has the identical 760 training positions and the identical
# 570 FKL / 190 RKL budget as the round-2 rule arms, so
#   lh_rand_sX - lh_rule      isolates "score-chosen RKL vs random RKL"
#   lh_rand_sX - lh_rule_rev  ditto vs the reversed rule
# and the 3 masks show the run-to-run spread of random split choice itself.
#
# Same protocol as rounds 1-2 (200 steps / lr 3e-6 / bs 64 / seed 0).
# After training: the 5-eval suite, merge of all 9 arms, the merged-arm
# analysis (+pre-registered teacher-LL strata), downstream generation eval
# for the 3 new arms, and the per-problem paired analysis on all 8 arms.
#
# Usage:  nohup bash run_lh_rand.sh > $ROOT/../../logs/... 2>&1 &
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$SCRIPT_DIR}
PARENT_DIR=${PARENT_DIR:-$REPO/tasks/mixed_loss_3arm_20261202}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$PARENT_DIR/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$PARENT_DIR/selected_repl_64.json}
POSITIONS=${POSITIONS:-$TASK_DIR/positions_lh_rand.npz}
POOL_POS=${POOL_POS:-$PARENT_DIR/pool_positions.npz}
COMMON_FLAG=${COMMON_FLAG:-mix_common_760}

ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
LOG=${LOG:-$REPO/outputs/logs/lh_rand_ctrl_20261203}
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

ARMS=( "lh_rand_s1 mix_fkl_lh_rand_s1" \
       "lh_rand_s2 mix_fkl_lh_rand_s2" \
       "lh_rand_s3 mix_fkl_lh_rand_s3" )
ALL_ARMS=( benefit reverse half double_fkl lh_rule lh_rule_rev \
           lh_rand_s1 lh_rand_s2 lh_rand_s3 )
DOWN_ARMS=( lh_rand_s1 lh_rand_s2 lh_rand_s3 )
STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
DATA_DIR=${DATA_DIR:-/root/autodl-tmp/models/datasets/eval_processed/boxed}
BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc23"}
N=${N:-8}
MAX_TOKENS=${MAX_TOKENS:-12288}

mkdir -p "$ROOT/eval/per_arm" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

log "LH_RAND REPO=$REPO ROOT=$ROOT TASK_DIR=$TASK_DIR"
log "MASK SUMMARY: $(python3 -I -c "import json;print(json.dumps(json.load(open('$TASK_DIR/mask_summary.json'))['cross_seed_overlap']))")"

# ---------------------------------------------------------------- train ----
for spec in "${ARMS[@]}"; do
  read -r name fklflag <<< "$spec"
  out=$ROOT/$name/train
  if [ -f "$out/step_0200/model.safetensors" ] || [ -f "$out/step_0200/pytorch_model.bin" ]; then
    log "SKIP train $name (checkpoint exists)"
    continue
  fi
  log "TRAIN $name fkl_flag=$fklflag"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$COMMON_FLAG" \
    --loss mixed --fkl-flag "$fklflag" \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$out" > "$LOG/${name}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$out/step_0200" ]; then
    log "TRAIN FAILED $name rc=$rc"; tail -40 "$LOG/${name}_train.log"; exit 4
  fi
  log "TRAIN DONE $name"
done

# ----------------------------------------------------------------- eval ----
PER=$ROOT/eval/per_arm
run_eval() {
  local tag=$1 name=$2 out_f=$3 logf=$4; shift 4
  if [ -s "$out_f" ]; then log "SKIP $tag $name (exists)"; return 0; fi
  log "EVAL $tag $name"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out_f" ]; then
    log "EVAL FAILED $tag $name rc=$rc"; tail -40 "$logf"; return 1
  fi
  log "DONE $tag $name"
}

for spec in "${ARMS[@]}"; do
  read -r name fklflag <<< "$spec"
  ckpt=$ROOT/$name/train/step_0200
  [ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; exit 5; }

  run_eval pool "$name" "$PER/pool_${name}.npz" "$LOG/pool_${name}.log" \
    "$PY" -I "$EVAL_POOL" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
    --teacher-path "$TEACHER" --device cuda \
    --max-response 7168 --segment 2048 --chunk 128 \
    --out "$PER/pool_${name}.npz" || exit 6

  run_eval holdout "$name" "$PER/holdout_${name}.json" "$LOG/holdout_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 64 \
    --out "$PER/holdout_${name}.json" || exit 6

  run_eval holdout_pos "$name" "$PER/holdout_pos_${name}.npz" "$LOG/holdout_pos_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT_POS" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 128 \
    --out "$PER/holdout_pos_${name}.npz" || exit 6

  run_eval teacher "$name" "$PER/teacher_eval_${name}.json" "$LOG/teacher_eval_${name}.log" \
    "$PY" -I "$EVAL_TEACHER" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 --chunk 64 \
    --out "$PER/teacher_eval_${name}.json" || exit 6

  run_eval teacher_pos "$name" "$PER/teacher_pos_${name}.npz" "$LOG/teacher_pos_${name}.log" \
    "$PY" -I "$EVAL_TEACHER_POS" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 \
    --out "$PER/teacher_pos_${name}.npz" || exit 6
done

# ---------------------------------------------------------------- merge ----
log "MERGE per-arm eval outputs (${#ALL_ARMS[@]} arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" \
  --arms "${ALL_ARMS[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals_9arm.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/merge_evals_9arm.log"; exit 7; fi

# --------------------------------------------------------------- analyze ---
log "ANALYZE mixed-loss 9 arms"
"$PY" -I "$ANALYZE" \
  --root "$ROOT" --task-dir "$TASK_DIR" \
  --joint4-root "$REPO/outputs/bal_joint4_20261129" \
  --extra-arms lh_rand_s1 lh_rand_s2 lh_rand_s3 \
  --out-dir "$ROOT/analysis" > "$LOG/analyze_mixed_9arm.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze_mixed_9arm.log"; exit 8; fi

# pre-registered check 1: teacher-LL strata, each random mask vs both rules
for a in lh_rand_s1 lh_rand_s2 lh_rand_s3; do
  for b in lh_rule lh_rule_rev; do
    run_eval ll_strata "$a vs $b" "$ROOT/ll_strata_${a}_${b}/REPORT_zh.md" \
      "$LOG/ll_strata_${a}_${b}.log" \
      "$PY" -I "$LL_STRATA" \
      --pool-eval "$ROOT/eval/pool_position_kl.npz" \
      --pool-features "$ROOT/eval/pool_base_features.npz" \
      --heldout-eval "$ROOT/eval/holdout_position_kl.npz" \
      --teacher-eval "$ROOT/eval/teacher_position_kl.npz" \
      --arm-a "$a" --arm-b "$b" \
      --out-dir "$ROOT/ll_strata_${a}_${b}" || exit 9
  done
done

# ------------------------------------------------------ downstream eval ----
log "DOWNSTREAM EVAL $N samples x $BENCHMARKS (3 new arms)"
for arm in "${DOWN_ARMS[@]}"; do
  model=$ROOT/$arm/train/step_0200
  out=$DOWNSTREAM_OUT/$arm
  if [ -s "$out/all_summary.json" ]; then log "SKIP downstream $arm"; continue; fi
  if [ ! -e "$model/config.json" ]; then log "MISSING model $arm: $model"; exit 10; fi
  log "DOWNSTREAM $arm"
  "$PY" -I "$EVAL_BENCH" \
    --model-path "$model" --tokenizer-path "$BASE" --tag "$arm" \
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

# aggregate all 8 arms into summary.csv / SUMMARY_zh.md
log "AGGREGATE downstream results (8 arms)"
"$PY" -I - <<PYEOF > "$LOG/aggregate_downstream.log" 2>&1
import csv, json
from pathlib import Path
arms = ["base", "reverse", "double_fkl", "lh_rule", "lh_rule_rev",
        "lh_rand_s1", "lh_rand_s2", "lh_rand_s3"]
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

# ------------------------------------------- per-problem paired analysis ---
log "PER-PROBLEM paired analysis (8 arms)"
"$PY" -I "$PER_PROBLEM" \
  --downstream-dir "$DOWNSTREAM_OUT" \
  --arms base reverse double_fkl lh_rule lh_rule_rev lh_rand_s1 lh_rand_s2 lh_rand_s3 \
  --out-dir "$DOWNSTREAM_OUT/per_problem" \
  > "$LOG/per_problem.log" 2>&1
rc=$?
log "PER-PROBLEM rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/per_problem.log"; exit 13; fi

touch "$ROOT/QUEUE_DONE_LH_RAND_ALL"
log "LH_RAND DONE: $ROOT/QUEUE_DONE_LH_RAND_ALL"
