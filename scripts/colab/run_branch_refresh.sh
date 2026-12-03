#!/bin/bash
# Trajectory-refresh branching experiment (2026-12-01).
#
# Fork three branches from one mid-training checkpoint (model + AdamW state):
#
#   A   continue the original frozen base trajectories
#   B   resample the *base* model on the same questions, freeze, then train
#   B2  a second independent base resample (pool_base2), for B-draw robustness
#   C   resample the *current student* on the same questions, freeze, then train
#
# Branches use full-position RKL by default (LOSS=fkl switches the branch
# objective to FKL; LOSS=rkl_fkl mixes the two), token-mean normalisation, and
# the same training-token budget.
#
# Each arm is a FULL pipeline under its own RUN_SUFFIX namespace: trunk
# (TRUNK_LOSS) -> branchpoint -> student pool -> held-out prefixes -> branches.
# RKL arm: RUN_SUFFIX= TRUNK_LOSS=rkl.  FKL arm: RUN_SUFFIX=_fkl
# TRUNK_LOSS=fkl (its branchpoint/C pool/frozen prefixes are FKL-trunk
# products, NOT shared with the RKL arm).  Shared across arms (loss-
# independent): the A pool, the B/B2 base-resampled pools, the held-out
# question list, and the train-prefix teacher cache.
# Absorption is measured on frozen prefixes:
#
#   train    the 64 original base trajectories (selected_64)
#   student  held-out-question rollouts sampled once from the branch checkpoint
#
# Stages are resumable; run them in one Colab session when possible because the
# trunk checkpoint includes a ~7 GB optimizer.pt.  Large artifacts live in
# WORK_ROOT (local /content); small results are synced to OUT_ROOT (Drive).
#
# Quick start (all stages, one session):
#   bash scripts/colab/run_branch_refresh.sh
#
# Individual stages:
#   STAGES="trunk" bash scripts/colab/run_branch_refresh.sh
#
# Key overrides:
#   BRANCH_STEP=100          trunk step to fork from
#   BRANCH_STEPS=50          branch token budget = 50 * one pass over A pool
#   TRUNK_TARGET_STEP=100    train the trunk up to this step
#   LOSS=rkl                 branch loss: rkl | fkl | rkl_fkl
#   FKL_WEIGHT=1.0           FKL weight when LOSS=rkl_fkl
#   TRUNK_LOSS=rkl           trunk loss (keep rkl for the controlled comparison)
#   RUN_SUFFIX=              output suffix, e.g. _fkl -> runs/step0100_fkl
#   BRANCHES="A B C"         branches to train/score/analyze; use "A B2 C" for
#                            the new-B replication (STAGES must match)
#   POOL2_SAMPLES=64         base resample size for B2 (per query)
#   POOL2_SEED=1             vLLM seed for the second base resample
#   LR=3e-6                  same optimizer/lr in trunk and branches
#   HELDOUT_PER_CLUSTER=2    held-out questions per query cluster
#   HELDOUT_SAMPLES=8        free generations per held-out question
#   WORK_ROOT=/content/branch_refresh_work
#   OUTPUT_ROOT=/content/drive/MyDrive/outputs
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)

PY=${PY:-${PYTHON:-${VENV_DIR:-/content/verl_env}/bin/python}}
BASE=${BASE_MODEL:-/content/models/Qwen3-1.7B}
TEACHER=${TEACHER_MODEL:-/content/models/Qwen3-4B-Instruct-2507}

# Experiment data is committed to the repo under assets/, so a fresh Colab
# runtime gets everything from `git pull` (models/env come from bootstrap).
ASSET_ROOT=${ASSET_ROOT:-$REPO/assets/branch_refresh_20261201}
DATA=${DATA:-$ASSET_ROOT/train_64.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$ASSET_ROOT/selected_64.json}
PROMPTS=${PROMPTS:-$ASSET_ROOT/prompts.pkl}
QUERIES=${QUERIES:-$ASSET_ROOT/diverse_queries_20261109.json}
PARQUET=${PARQUET:-$ASSET_ROOT/train_opd_5120.parquet}

OUTPUT_ROOT=${OUTPUT_ROOT:-/content/drive/MyDrive/outputs}
OUT_ROOT=${OUT_ROOT:-$OUTPUT_ROOT/branch_refresh_20261201}
WORK_ROOT=${WORK_ROOT:-/content/branch_refresh_work}

TRUNK_TARGET_STEP=${TRUNK_TARGET_STEP:-100}
BRANCH_STEP=${BRANCH_STEP:-100}
BRANCH_STEPS=${BRANCH_STEPS:-50}
LOSS=${LOSS:-rkl}
FKL_WEIGHT=${FKL_WEIGHT:-1.0}
TRUNK_LOSS=${TRUNK_LOSS:-rkl}
RUN_SUFFIX=${RUN_SUFFIX:-}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
TOPK=${TOPK:-128}
POOL_SAMPLES=${POOL_SAMPLES:-64}
POOL2_SAMPLES=${POOL2_SAMPLES:-64}
POOL2_SEED=${POOL2_SEED:-1}
HELDOUT_PER_CLUSTER=${HELDOUT_PER_CLUSTER:-2}
HELDOUT_SAMPLES=${HELDOUT_SAMPLES:-8}
EVAL_FRACS=${EVAL_FRACS:-0,0.2,0.4,0.6,0.8,1.0}
BRANCH_TOKENS=${BRANCH_TOKENS:-}
DEVICE=${DEVICE:-cuda}

BRANCHES=${BRANCHES:-A B C}
STAGES=${STAGES:-"prep trunk pool_base pool_student heldout_prefix branch_A branch_B branch_C accuracy analyze sync"}

TRAIN=$REPO/scripts/analysis/train_fixed_pool_branch_rkl.py
COLLECT=$REPO/scripts/analysis/collect_pool_rollouts.py
SELECT_DIVERSE=$REPO/scripts/analysis/select_diverse_pool.py
GEN=$REPO/scripts/analysis/gen_rollouts_for_queries.py
CACHE=$REPO/scripts/analysis/cache_teacher_topk.py
SCORE=$REPO/scripts/analysis/score_branch_rollouts.py
ANALYZE=$REPO/scripts/analysis/analyze_branch_refresh.py

STEP_TAG=step$(printf '%04d' "$BRANCH_STEP")
RUN_TAG=${STEP_TAG}${RUN_SUFFIX}
TRUNK_DIR=$WORK_ROOT/trunk${RUN_SUFFIX}
RUN_ROOT=${RUN_ROOT:-$WORK_ROOT/runs/$RUN_TAG}
BRANCH_ROOT=$RUN_ROOT/branches
POOL_B=$WORK_ROOT/pools/base_resampled
POOL_B2=$WORK_ROOT/pools/base_resampled2
POOL_C=$WORK_ROOT/pools/student_${STEP_TAG}${RUN_SUFFIX}
PREFIX=$WORK_ROOT/prefixes
HELD=$WORK_ROOT/heldout
# Per-arm (RUN_SUFFIX) artifacts: the trunk, the student pool and the frozen
# held-out prefixes belong to *this* arm's branchpoint, so each loss runs its
# own full pipeline.  With RUN_SUFFIX empty these reduce to the legacy paths.
HELD_ROLLOUTS=$HELD/${STEP_TAG}${RUN_SUFFIX}_rollouts.jsonl
STU_PREFIX=$PREFIX/student_${STEP_TAG}${RUN_SUFFIX}.jsonl
STU_CACHE=$PREFIX/student_${STEP_TAG}${RUN_SUFFIX}_teacher_top${TOPK}.npz
ACC=$RUN_ROOT/accuracy
LOG=$WORK_ROOT/logs
RESULT=$RUN_ROOT/results
SEED_JSON=$PREFIX/seed.json

mkdir -p "$OUT_ROOT" "$WORK_ROOT" "$LOG" "$RESULT" "$ACC" "$PREFIX" "$HELD"

say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { printf '[%s] ERROR: %s\n' "$(date '+%F %T')" "$*" >&2; exit 1; }

[ -x "$PY" ] || die "python not found: $PY"
[ -f "$BASE/config.json" ] || die "base model missing: $BASE"
[ -f "$TEACHER/config.json" ] || die "teacher model missing: $TEACHER"
[ -f "$DATA" ] || die "training pool missing: $DATA (upload it or set DATA)"
[ -f "$SELECTED_TRAIN" ] || die "selected_64 missing: $SELECTED_TRAIN"
[ -f "$PROMPTS" ] || die "prompts.pkl missing: $PROMPTS"
[ -f "$QUERIES" ] || die "diverse_queries json missing: $QUERIES"
[ -f "$PARQUET" ] || die "training parquet missing: $PARQUET"
nvidia-smi -L 2>/dev/null | grep -q GPU || die "no GPU visible"

if [ -z "$BRANCH_TOKENS" ]; then
  BRANCH_TOKENS=$("$PY" - "$DATA" "$SELECTED_TRAIN" "$BRANCH_STEPS" <<'PY'
import json, sys
data, selected, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(line) for line in open(data)]
sel = json.load(open(selected))
toks = sum(min(len(rows[i]["response_ids"]), 7168) for i in sel)
print(steps * toks)
PY
)
fi
say "BRANCH_TOKENS=$BRANCH_TOKENS (~$BRANCH_STEPS passes over the A pool)"

train_spec() {  # branch data selected
  case "$1" in
    A) echo "$DATA $SELECTED_TRAIN" ;;
    B) echo "$POOL_B/teacher_logp.jsonl $POOL_B/state_diversity/selected_64.json" ;;
    B2) echo "$POOL_B2/teacher_logp.jsonl $POOL_B2/state_diversity/selected_64.json" ;;
    C) echo "$POOL_C/teacher_logp.jsonl $POOL_C/state_diversity/selected_64.json" ;;
    *) die "unknown branch $1" ;;
  esac
}

sync_results() {
  local dst=$OUT_ROOT/results/$RUN_TAG
  mkdir -p "$dst"
  cp -f "$RESULT"/analysis.json "$dst"/ 2>/dev/null || true
  cp -f "$RESULT"/REPORT_zh.md "$dst"/ 2>/dev/null || true
  cp -f "$PREFIX"/seed.json "$dst"/ 2>/dev/null || true
  cp -f "$HELD"/heldout_queries.json "$dst"/ 2>/dev/null || true
  cp -r "$ACC" "$dst"/ 2>/dev/null || true
  for b in $BRANCHES; do
    local bd=$BRANCH_ROOT/$b
    [ -d "$bd" ] || continue
    mkdir -p "$dst/branch_$b"
    cp -f "$bd"/config.json "$bd"/metrics.jsonl "$bd"/eval_metrics.jsonl \
          "$bd"/final.json "$dst/branch_$b"/ 2>/dev/null || true
    [ -d "$bd/eval" ] && cp -r "$bd/eval" "$dst/branch_$b"/ 2>/dev/null || true
  done
  cp -f "$LOG"/*.log "$dst"/ 2>/dev/null || true
  say "synced small results -> $dst"
}

run_stage() {
  local stage=$1
  say "===== stage: $stage ====="
  case "$stage" in
    prep)
      "$PY" -I "$REPO/scripts/analysis/make_heldout_queries.py" \
        --prompts "$PROMPTS" --queries "$QUERIES" \
        --per-cluster "$HELDOUT_PER_CLUSTER" --seed "$SEED" \
        --out "$HELD/heldout_queries.json" > "$LOG/make_heldout_queries.log" 2>&1 \
        || { tail -40 "$LOG/make_heldout_queries.log"; die "make_heldout_queries failed"; }
      "$PY" -I "$CACHE" \
        --data "$DATA" --selected "$SELECTED_TRAIN" \
        --teacher-path "$TEACHER" --topk "$TOPK" --device "$DEVICE" \
        --out-jsonl "$PREFIX/train_prefix.jsonl" \
        --out-cache "$PREFIX/train_prefix_teacher_top${TOPK}.npz" \
        > "$LOG/cache_train_prefix.log" 2>&1 \
        || { tail -40 "$LOG/cache_train_prefix.log"; die "train-prefix teacher cache failed"; }
      "$PY" - "$DATA" "$SELECTED_TRAIN" "$BRANCH_TOKENS" "$SEED_JSON" <<'PY'
import json, sys
data, selected, budget, out = sys.argv[1:]
rows = [json.loads(line) for line in open(data)]
sel = json.load(open(selected))
toks = sum(min(len(rows[i]["response_ids"]), 7168) for i in sel)
json.dump({"tokens_per_pass": toks, "branch_token_budget": int(budget),
           "selected": sel, "data": data}, open(out, "w"), indent=2)
PY
      ;;

    restore_run)
      # Restore the small per-branch results of an earlier run from OUT_ROOT
      # (Drive), so a new branch (e.g. B2) can be compared with the old A/B/C
      # without retraining them.  Large checkpoints are not needed for the
      # analysis; accuracy rollouts are restored too.
      local src=$OUT_ROOT/results/$STEP_TAG
      [ -d "$src" ] || die "no synced results to restore: $src"
      if [ -f "$BRANCH_ROOT/A/final.json" ] \
         && [ -f "$BRANCH_ROOT/B/final.json" ] \
         && [ -f "$BRANCH_ROOT/C/final.json" ]; then
        say "run root already has A/B/C; skip restore"
        return 0
      fi
      for b in A B C; do
        [ -d "$src/branch_$b" ] || { say "missing $src/branch_$b; skip"; continue; }
        mkdir -p "$BRANCH_ROOT/$b"
        cp -f "$src/branch_$b"/config.json \
              "$src/branch_$b"/eval_metrics.jsonl \
              "$src/branch_$b"/final.json "$BRANCH_ROOT/$b"/ 2>/dev/null || true
        [ -d "$src/branch_$b/eval" ] \
          && cp -r "$src/branch_$b/eval" "$BRANCH_ROOT/$b"/ 2>/dev/null || true
        "$PY" - "$BRANCH_ROOT/$b/eval_metrics.jsonl" "$BRANCH_ROOT/$b/eval" <<'PY'
import json, pathlib, sys
metrics, evald = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if metrics.exists():
    rows = []
    for line in metrics.read_text().splitlines():
        r = json.loads(line)
        if r.get("npz"):
            r["npz"] = str(evald / pathlib.Path(r["npz"]).name)
        rows.append(r)
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows))
PY
      done
      if [ -d "$src/accuracy" ]; then
        mkdir -p "$ACC"
        cp -r "$src/accuracy/." "$ACC"/ 2>/dev/null || true
      fi
      cp -f "$src/heldout_queries.json" "$HELD/" 2>/dev/null || true
      say "restored A/B/C small results from $src"
      ;;

    trunk)
      local target=$TRUNK_TARGET_STEP
      local target_tag
      target_tag=$(printf '%04d' "$target")
      if [ -f "$TRUNK_DIR/step_$target_tag/model.safetensors" ] \
         || [ -f "$TRUNK_DIR/step_$target_tag/pytorch_model.bin" ]; then
        say "trunk step $target already exists; skip"
        return 0
      fi
      local latest_step=0 latest_dir=""
      for d in "$TRUNK_DIR"/step_*; do
        [ -d "$d" ] || continue
        [ -f "$d/optimizer.pt" ] || continue
        local s=${d##*/step_}; s=$((10#$s))
        if [ "$s" -gt "$latest_step" ] && [ "$s" -lt "$target" ]; then
          latest_step=$s; latest_dir=$d
        fi
      done
      if [ -n "$latest_dir" ]; then
        local add=$((target - latest_step))
        say "resume trunk $latest_dir -> step $target (+$add)"
        "$PY" -I "$TRAIN" \
          --data "$DATA" --selected "$SELECTED_TRAIN" \
          --resume-dir "$latest_dir" --teacher-path "$TEACHER" \
          --loss "$TRUNK_LOSS" \
          --steps "$add" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
          --save-at "$target" --save-optimizer --device "$DEVICE" \
          --out-dir "$TRUNK_DIR" > "$LOG/trunk_${latest_step}_${target}.log" 2>&1
      else
        say "train trunk base -> step $target"
        "$PY" -I "$TRAIN" \
          --data "$DATA" --selected "$SELECTED_TRAIN" \
          --model-path "$BASE" --teacher-path "$TEACHER" \
          --loss "$TRUNK_LOSS" \
          --steps "$target" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
          --save-at "$target" --save-optimizer --device "$DEVICE" \
          --out-dir "$TRUNK_DIR" > "$LOG/trunk_0_${target}.log" 2>&1
      fi
      local rc=$?
      [ "$rc" -eq 0 ] || { tail -40 "$LOG"/trunk_*.log; die "trunk failed rc=$rc"; }
      [ -f "$TRUNK_DIR/step_$target_tag/optimizer.pt" ] \
        || die "trunk checkpoint/optimizer missing after run"
      ;;

    pool_base)
      if [ -f "$POOL_B/state_diversity/selected_64.json" ]; then
        say "base resampled pool exists; skip"
        return 0
      fi
      "$PY" -I "$COLLECT" \
        --model-path "$BASE" --teacher-path "$TEACHER" \
        --queries "$QUERIES" --prompts "$PROMPTS" \
        --parquet "$PARQUET" --n-samples "$POOL_SAMPLES" --seed "$SEED" \
        --out-dir "$POOL_B" > "$LOG/pool_base.log" 2>&1 \
        || { tail -40 "$LOG/pool_base.log"; die "pool_base collection failed"; }
      "$PY" -I "$SELECT_DIVERSE" --states "$POOL_B/teacher_states.npz" \
        --out-dir "$POOL_B/state_diversity" > "$LOG/pool_base_select.log" 2>&1 \
        || { tail -40 "$LOG/pool_base_select.log"; die "pool_base selection failed"; }
      ;;

    pool_base2)
      if [ -f "$POOL_B2/state_diversity/selected_64.json" ]; then
        say "second base resampled pool exists; skip"
        return 0
      fi
      "$PY" -I "$COLLECT" \
        --model-path "$BASE" --teacher-path "$TEACHER" \
        --queries "$QUERIES" --prompts "$PROMPTS" \
        --parquet "$PARQUET" --n-samples "$POOL2_SAMPLES" --seed "$POOL2_SEED" \
        --out-dir "$POOL_B2" > "$LOG/pool_base2.log" 2>&1 \
        || { tail -40 "$LOG/pool_base2.log"; die "pool_base2 collection failed"; }
      "$PY" -I "$SELECT_DIVERSE" --states "$POOL_B2/teacher_states.npz" \
        --out-dir "$POOL_B2/state_diversity" > "$LOG/pool_base2_select.log" 2>&1 \
        || { tail -40 "$LOG/pool_base2_select.log"; die "pool_base2 selection failed"; }
      ;;

    pool_student)
      local ckpt=$TRUNK_DIR/step_$(printf '%04d' "$BRANCH_STEP")
      [ -f "$ckpt/config.json" ] || die "branch checkpoint missing: $ckpt"
      if [ -f "$POOL_C/state_diversity/selected_64.json" ]; then
        say "student resampled pool exists; skip"
        return 0
      fi
      "$PY" -I "$COLLECT" \
        --model-path "$ckpt" --teacher-path "$TEACHER" \
        --queries "$QUERIES" --prompts "$PROMPTS" \
        --parquet "$PARQUET" --n-samples "$POOL_SAMPLES" --seed "$SEED" \
        --out-dir "$POOL_C" > "$LOG/pool_student.log" 2>&1 \
        || { tail -40 "$LOG/pool_student.log"; die "pool_student collection failed"; }
      "$PY" -I "$SELECT_DIVERSE" --states "$POOL_C/teacher_states.npz" \
        --out-dir "$POOL_C/state_diversity" > "$LOG/pool_student_select.log" 2>&1 \
        || { tail -40 "$LOG/pool_student_select.log"; die "pool_student selection failed"; }
      ;;

    heldout_prefix)
      local ckpt=$TRUNK_DIR/step_$(printf '%04d' "$BRANCH_STEP")
      local tag=step$(printf '%04d' "$BRANCH_STEP")
      [ -f "$ckpt/config.json" ] || die "branch checkpoint missing: $ckpt"
      [ -f "$HELD/heldout_queries.json" ] || die "run prep first"
      if [ ! -s "$HELD_ROLLOUTS" ]; then
        "$PY" -I "$GEN" \
          --model-path "$ckpt" --queries "$HELD/heldout_queries.json" \
          --prompts "$PROMPTS" --parquet "$PARQUET" \
          --n-queries 0 --n-samples "$HELDOUT_SAMPLES" --seed "$SEED" \
          --out "$HELD_ROLLOUTS" > "$LOG/heldout_gen_${STEP_TAG}${RUN_SUFFIX}.log" 2>&1 \
          || { tail -40 "$LOG/heldout_gen_${STEP_TAG}${RUN_SUFFIX}.log"; die "heldout generation failed"; }
      fi
      "$PY" -I "$CACHE" \
        --data "$HELD_ROLLOUTS" \
        --teacher-path "$TEACHER" --topk "$TOPK" --device "$DEVICE" \
        --out-jsonl "$STU_PREFIX" \
        --out-cache "$STU_CACHE" \
        > "$LOG/cache_heldout_${STEP_TAG}${RUN_SUFFIX}.log" 2>&1 \
        || { tail -40 "$LOG/cache_heldout_${STEP_TAG}${RUN_SUFFIX}.log"; die "heldout cache failed"; }
      "$PY" -I "$SCORE" --rollouts "$STU_PREFIX" \
        --out "$ACC/branchpoint.json" > "$LOG/score_branchpoint${RUN_SUFFIX}.log" 2>&1 \
        || die "branchpoint scoring failed"
      ;;

    branch_A|branch_B|branch_B2|branch_C)
      local b=${stage#branch_}
      local out=$BRANCH_ROOT/$b
      if [ -f "$out/final.json" ]; then
        say "branch $b already finished; skip"
        return 0
      fi
      read -r bdata bsel <<< "$(train_spec "$b")"
      local ckpt=$TRUNK_DIR/step_$(printf '%04d' "$BRANCH_STEP")
      local tag=step$(printf '%04d' "$BRANCH_STEP")
      [ -f "$ckpt/optimizer.pt" ] || die "optimizer state missing: $ckpt/optimizer.pt"
      for f in "$PREFIX/train_prefix.jsonl" \
               "$PREFIX/train_prefix_teacher_top${TOPK}.npz" \
               "$STU_PREFIX" "$STU_CACHE"; do
        [ -f "$f" ] || die "missing eval prefix: $f (run prep/heldout_prefix first)"
      done
      say "train branch $b from $ckpt on $bdata"
      "$PY" -I "$TRAIN" \
        --data "$bdata" --selected "$bsel" \
        --init-from "$ckpt" --require-optimizer --teacher-path "$TEACHER" \
        --loss "$LOSS" --fkl-weight "$FKL_WEIGHT" \
        --token-budget "$BRANCH_TOKENS" --lr "$LR" --batch-size "$BS" \
        --seed "$SEED" --device "$DEVICE" --out-dir "$out" \
        --eval-prefix "train=$PREFIX/train_prefix.jsonl::$PREFIX/train_prefix_teacher_top${TOPK}.npz" \
        --eval-prefix "student=$STU_PREFIX::$STU_CACHE" \
        --eval-fracs "$EVAL_FRACS" \
        > "$LOG/branch_${b}_${RUN_TAG}.log" 2>&1
      local rc=$?
      [ "$rc" -eq 0 ] || { tail -60 "$LOG/branch_${b}_${RUN_TAG}.log"; die "branch $b failed rc=$rc"; }
      ;;

    accuracy)
      local tag=step$(printf '%04d' "$BRANCH_STEP")
      for b in $BRANCHES; do
        local bd=$BRANCH_ROOT/$b
        [ -f "$bd/final.json" ] || { say "branch $b not finished; skip accuracy"; continue; }
        if [ ! -s "$ACC/${b}_final_rollouts.jsonl" ]; then
          local fckpt
          fckpt=$("$PY" -c "import json;print(json.load(open('$bd/final.json'))['checkpoint'])")
          [ -f "$fckpt/config.json" ] || die "final checkpoint missing for $b: $fckpt"
          "$PY" -I "$GEN" \
            --model-path "$fckpt" --queries "$HELD/heldout_queries.json" \
            --prompts "$PROMPTS" --parquet "$PARQUET" \
            --n-queries 0 --n-samples "$HELDOUT_SAMPLES" --seed "$SEED" \
            --out "$ACC/${b}_final_rollouts.jsonl" \
            > "$LOG/acc_gen_${RUN_TAG}_${b}.log" 2>&1 \
            || { tail -40 "$LOG/acc_gen_${RUN_TAG}_${b}.log"; die "accuracy generation $b failed"; }
        fi
        "$PY" -I "$SCORE" --rollouts "$ACC/${b}_final_rollouts.jsonl" \
          --out "$ACC/${b}_final.json" > "$LOG/acc_score_${RUN_TAG}_${b}.log" 2>&1 \
          || die "accuracy scoring $b failed"
      done
      ;;

    analyze)
      local tag=step$(printf '%04d' "$BRANCH_STEP")
      "$PY" -I "$ANALYZE" \
        --work-root "$RUN_ROOT" --out-dir "$RESULT" \
        --branches $BRANCHES \
        --set-jsonl "train=$PREFIX/train_prefix.jsonl" \
        --set-jsonl "student=$STU_PREFIX" \
        > "$LOG/analyze_${RUN_TAG}.log" 2>&1 \
        || { tail -60 "$LOG/analyze_${RUN_TAG}.log"; die "analysis failed"; }
      ;;

    sync)
      sync_results
      ;;

    *)
      die "unknown stage: $stage"
      ;;
  esac
}

for stage in $STAGES; do
  run_stage "$stage"
done

say "ALL DONE"
