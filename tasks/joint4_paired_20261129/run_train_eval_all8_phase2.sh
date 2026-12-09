#!/bin/bash
# joint4 paired phase 2 (2026-11-29): HH and LL quadrants.
#
# Phase 1 (run_train_eval.sh) trains/evaluates HL and LH.  This script is
# started automatically after phase 1 writes QUEUE_DONE and adds the other two
# quadrants:
#   hh_rkl / hh_fkl  share bal_joint4_HH (760 positions)
#   ll_rkl / ll_fkl  share bal_joint4_LL (760 positions)
#
# After the four new arms are trained and evaluated, it re-merges all 8 arms
# and re-runs the stratified / teacher-quadrant / paired analyses with
# config_all8.json (so the final eval files and reports cover all quadrants).
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$REPO/tasks/joint4_paired_20261129}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$TASK_DIR/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$TASK_DIR/selected_repl_64.json}
POSITIONS=${POSITIONS:-$TASK_DIR/positions.npz}
CONFIG=${CONFIG:-$TASK_DIR/config_all8.json}
POOL_POS=${POOL_POS:-$TASK_DIR/pool_positions.npz}

ROOT=${ROOT:-$REPO/outputs/bal_joint4_20261129}
LOG=${LOG:-$REPO/outputs/logs/bal_joint4_20261129}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py
ANALYZE=$REPO/scripts/analysis/analyze_heldout_stratified.py
ANALYZE_TEACHER=$REPO/scripts/analysis/analyze_teacher_position_quadrants.py
ANALYZE_PAIRED=$REPO/scripts/analysis/analyze_joint4_paired.py

STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

mkdir -p "$ROOT/eval" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

log "PHASE2 REPO=$REPO"
log "PHASE2 ROOT=$ROOT"
log "PHASE2 CONFIG=$CONFIG"

# --- preflight -------------------------------------------------------------
missing=0
for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" "$SELECTED_TRAIN" \
         "$SELECTED_HELDOUT" "$POOL_POS" "$POSITIONS" "$CONFIG"; do
  if [ ! -e "$f" ]; then
    log "MISSING: $f"
    missing=1
  fi
done
[ "$missing" -eq 0 ] || { log "phase2 preflight failed"; exit 2; }

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  log "no GPU detected; this queue is intended for a GPU machine"
  exit 3
fi

# --- train phase-2 arms ----------------------------------------------------
ARMS=(
  "hh_rkl bal_joint4_HH rkl"
  "hh_fkl bal_joint4_HH fkl"
  "ll_rkl bal_joint4_LL rkl"
  "ll_fkl bal_joint4_LL fkl"
)
# all 8 arms for the final merge / analyses
ALL_ARMS=(hl_rkl hl_fkl lh_rkl lh_fkl hh_rkl hh_fkl ll_rkl ll_fkl)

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

# --- eval phase-2 arms (per arm) ------------------------------------------
PER=$ROOT/eval/per_arm
mkdir -p "$PER"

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

  run_eval pool "$name" "$PER/pool_${name}.npz" "$LOG/pool_${name}.log" \
    "$PY" -I "$EVAL_POOL" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
    --teacher-path "$TEACHER" --device cuda \
    --max-response 7168 --segment 2048 --chunk 128 \
    --out "$PER/pool_${name}.npz" || exit 6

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

  run_eval teacher "$name" "$PER/teacher_eval_${name}.json" \
    "$LOG/teacher_eval_${name}.log" \
    "$PY" -I "$EVAL_TEACHER" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 --chunk 64 \
    --out "$PER/teacher_eval_${name}.json" || exit 6

  run_eval teacher_pos "$name" "$PER/teacher_pos_${name}.npz" \
    "$LOG/teacher_pos_${name}.log" \
    "$PY" -I "$EVAL_TEACHER_POS" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 \
    --out "$PER/teacher_pos_${name}.npz" || exit 6
done

# --- merge all 8 arms ------------------------------------------------------
log "MERGE per-arm eval outputs (8 arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" --arms "${ALL_ARMS[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals_all8.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/merge_evals_all8.log"
  exit 7
fi

# --- analyses with config_all8 --------------------------------------------
log "ANALYZE heldout stratified (all 8 arms)"
"$PY" -I "$ANALYZE" \
  --heldout-npz "$ROOT/eval/holdout_position_kl.npz" \
  --train-npz "$POSITIONS" --config "$CONFIG" \
  --out-dir "$ROOT/heldout_stratified" > "$LOG/analyze_heldout_stratified_all8.log" 2>&1
log "ANALYZE rc=$?"

log "ANALYZE teacher quadrants per arm (all 8 arms)"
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

log "ANALYZE paired joint4 (all 4 quadrants)"
"$PY" -I "$ANALYZE_PAIRED" \
  --pool-npz "$ROOT/eval/pool_position_kl.npz" \
  --heldout-npz "$ROOT/eval/holdout_position_kl.npz" \
  --teacher-npz "$ROOT/eval/teacher_position_kl.npz" \
  --train-npz "$POSITIONS" --config "$CONFIG" \
  --out-dir "$ROOT/paired_analysis" > "$LOG/analyze_paired_all8.log" 2>&1
log "ANALYZE paired rc=$?"

touch "$ROOT/QUEUE_DONE_ALL8"
log "ALL 8 ARMS DONE: $ROOT/QUEUE_DONE_ALL8"
