#!/bin/bash
# Balanced 4-quadrant x {RKL,FKL} experiment (2026-11-28).
#
# Trains 8 arms (4 entropy quadrants x 2 losses), then evaluates:
#   - pool per-position KL
#   - held-out repl64 aggregate + per-position
#   - teacher eval aggregate (optional per-position)
#   - stratified held-out analysis
#
# All paths are overridable via environment variables. Example on a new box:
#   REPO=/data/OPSD_OnPolicyDistillation \
#   PY=/opt/conda/envs/verl_opd/bin/python \
#   BASE=/models/Qwen3-1.7B TEACHER=/models/Qwen3-4B-Instruct-2507 \
#   bash tasks/balanced_quadrants_20261128/run_train_eval.sh
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$REPO/tasks/balanced_quadrants_20261128}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$TASK_DIR/selected_64.json}
if [ ! -f "$SELECTED_TRAIN" ]; then
  SELECTED_TRAIN=$REPO/outputs/multiquery_fixed_20261109/state_diversity/selected_64.json
fi
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$TASK_DIR/selected_repl_64.json}
if [ ! -f "$SELECTED_HELDOUT" ]; then
  SELECTED_HELDOUT=$REPO/outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json
fi
POSITIONS=${POSITIONS:-$TASK_DIR/positions.npz}
CONFIG=${CONFIG:-$TASK_DIR/config.json}
POOL_POS=${POOL_POS:-$TASK_DIR/pool_positions.npz}
if [ ! -f "$POOL_POS" ]; then
  POOL_POS=$REPO/outputs/shape_arms_20261116/positions.npz
fi

ROOT=${ROOT:-$REPO/outputs/bal_quad_20261128}
LOG=${LOG:-$REPO/outputs/logs/bal_quad_20261128}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py
ANALYZE=$REPO/scripts/analysis/analyze_heldout_stratified.py
ANALYZE_TEACHER=$REPO/scripts/analysis/analyze_teacher_position_quadrants.py

STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
RUN_POOL=${RUN_POOL:-1}
RUN_HELDOUT=${RUN_HELDOUT:-1}
RUN_TEACHER_EVAL=${RUN_TEACHER_EVAL:-1}
RUN_TEACHER_POSITION=${RUN_TEACHER_POSITION:-1}

mkdir -p "$ROOT/eval" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

log "REPO=$REPO"
log "PY=$PY"
log "BASE=$BASE"
log "TEACHER=$TEACHER"
log "ROOT=$ROOT"

# --- preflight -------------------------------------------------------------
missing=0
for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" "$SELECTED_TRAIN" \
         "$SELECTED_HELDOUT" "$POOL_POS" "$POSITIONS" "$CONFIG"; do
  if [ ! -e "$f" ]; then
    log "MISSING: $f"
    missing=1
  fi
done
[ "$missing" -eq 0 ] || { log "preflight failed"; exit 2; }

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  log "no GPU detected; this queue is intended for a GPU machine"
  exit 3
fi

# --- train ----------------------------------------------------------------
# name / flag / loss
ARMS=(
  "hh_rkl bal_rkl_match_HH rkl"
  "hh_fkl bal_fkl_match_HH fkl"
  "hl_rkl bal_rkl_match_HL rkl"
  "hl_fkl bal_fkl_match_HL fkl"
  "lh_rkl bal_rkl_match_LH rkl"
  "lh_fkl bal_fkl_match_LH fkl"
  "ll_rkl bal_rkl_match_LL rkl"
  "ll_fkl bal_fkl_match_LL fkl"
)

for spec in "${ARMS[@]}"; do
  read -r name flag loss <<< "$spec"
  out=$ROOT/$name/train
  if [ -f "$out/step_0200/model.safetensors" ] || [ -f "$out/step_0200/pytorch_model.bin" ]; then
    log "SKIP train $name (checkpoint exists)"
    continue
  fi
  log "TRAIN $name flag=$flag loss=$loss"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$flag" --loss "$loss" \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$out" > "$LOG/${name}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$out/step_0200" ]; then
    log "TRAIN FAILED $name rc=$rc"
    tail -40 "$LOG/${name}_train.log"
    exit 4
  fi
  log "TRAIN DONE $name"
done

# --- eval (per arm) -------------------------------------------------------
# base + one arm + teacher fits in 32 GB; base + all 8 arms does not, so every
# stage runs per arm and merge_per_arm_evals.py combines the outputs.
PER=$ROOT/eval/per_arm
mkdir -p "$PER"

ARMS_NAMES=()
for spec in "${ARMS[@]}"; do
  read -r name flag loss <<< "$spec"
  ARMS_NAMES+=("$name")
done

# reuse the early pause-eval teacher results for hh_rkl when available
if [ -s "$ROOT/early_eval/teacher_eval_kl_hh_rkl.json" ] \
   && [ ! -s "$PER/teacher_eval_hh_rkl.json" ]; then
  cp "$ROOT/early_eval/teacher_eval_kl_hh_rkl.json" "$PER/teacher_eval_hh_rkl.json"
fi
if [ -s "$ROOT/early_eval/teacher_position_kl_hh_rkl.npz" ] \
   && [ ! -s "$PER/teacher_pos_hh_rkl.npz" ]; then
  cp "$ROOT/early_eval/teacher_position_kl_hh_rkl.npz" "$PER/teacher_pos_hh_rkl.npz"
fi

run_eval() {  # tag name out logfile cmd...
  local tag=$1 name=$2 out=$3 logf=$4
  shift 4
  if [ -s "$out" ]; then
    log "SKIP $tag $name (exists)"
    return 0
  fi
  log "EVAL $tag $name"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
    log "EVAL FAILED $tag $name rc=$rc"
    tail -40 "$logf"
    return 1
  fi
  return 0
}

for spec in "${ARMS[@]}"; do
  read -r name flag loss <<< "$spec"
  ckpt=$ROOT/$name/train/step_0200
  [ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; exit 5; }

  if [ "$RUN_POOL" = "1" ]; then
    run_eval pool "$name" "$PER/pool_${name}.npz" "$LOG/pool_${name}.log" \
      "$PY" -I "$EVAL_POOL" \
      --data "$DATA" --selected "$SELECTED_TRAIN" \
      --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
      --teacher-path "$TEACHER" --device cuda \
      --max-response 7168 --segment 2048 --chunk 128 \
      --out "$PER/pool_${name}.npz" || exit 6
  fi

  if [ "$RUN_HELDOUT" = "1" ]; then
    run_eval holdout "$name" "$PER/holdout_${name}.json" \
      "$LOG/holdout_${name}.log" \
      "$PY" -I "$EVAL_HOLDOUT" \
      --data "$DATA" --selected "$SELECTED_HELDOUT" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --chunk 64 \
      --out "$PER/holdout_${name}.json" || exit 6

    run_eval holdout_pos "$name" "$PER/holdout_pos_${name}.npz" \
      "$LOG/holdout_pos_${name}.log" \
      "$PY" -I "$EVAL_HOLDOUT_POS" \
      --data "$DATA" --selected "$SELECTED_HELDOUT" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --chunk 128 \
      --out "$PER/holdout_pos_${name}.npz" || exit 6
  fi

  if [ "$RUN_TEACHER_EVAL" = "1" ]; then
    run_eval teacher "$name" "$PER/teacher_eval_${name}.json" \
      "$LOG/teacher_eval_${name}.log" \
      "$PY" -I "$EVAL_TEACHER" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --max-response 16384 --chunk 64 \
      --out "$PER/teacher_eval_${name}.json" || exit 6
  fi

  if [ "$RUN_TEACHER_POSITION" = "1" ]; then
    run_eval teacher_pos "$name" "$PER/teacher_pos_${name}.npz" \
      "$LOG/teacher_pos_${name}.log" \
      "$PY" -I "$EVAL_TEACHER_POS" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --max-response 16384 \
      --out "$PER/teacher_pos_${name}.npz" || exit 6
  fi
done

log "MERGE per-arm eval outputs"
"$PY" -I "$MERGE" --per-arm-dir "$PER" --arms "${ARMS_NAMES[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/merge_evals.log"
  exit 7
fi

log "ANALYZE heldout stratified"
"$PY" -I "$ANALYZE" \
  --heldout-npz "$ROOT/eval/holdout_position_kl.npz" \
  --train-npz "$POSITIONS" --config "$CONFIG" \
  --out-dir "$ROOT/heldout_stratified" > "$LOG/analyze_heldout_stratified.log" 2>&1
log "ANALYZE rc=$?"

log "ANALYZE teacher quadrants per arm"
while read -r m q; do
  [ -n "$m" ] || continue
  "$PY" -I "$ANALYZE_TEACHER" \
    --positions "$ROOT/eval/teacher_position_kl.npz" \
    --model-name "$m" --target-quadrant "$q" --target-rkl 0.2 \
    --data-glob "$REPO/scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl" \
    --out-dir "$ROOT/teacher_quadrant/$m" \
    > "$LOG/analyze_teacher_${m}.log" 2>&1
  log "ANALYZE teacher $m rc=$?"
done < <("$PY" -I -c "import json; c=json.load(open('$CONFIG'))['arms']; [print(v['model'], v['quadrant']) for v in c.values()]")

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
