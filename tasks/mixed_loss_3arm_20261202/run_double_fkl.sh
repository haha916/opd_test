#!/bin/bash
# Fourth arm: double_fkl = all 760 shared positions use FKL (HL and LH both FKL).
#
# This gives two one-variable comparisons against the existing arms:
#   double_fkl - benefit : HL RKL -> FKL, LH fixed FKL
#   double_fkl - reverse : LH RKL -> FKL, HL fixed FKL
#
# Same protocol as the other arms (200 steps / lr 3e-6 / bs 64 / seed 0).
# Reuses the existing per-arm eval files and re-merges all four arms.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$SCRIPT_DIR}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$TASK_DIR/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$TASK_DIR/selected_repl_64.json}
POSITIONS=${POSITIONS:-$TASK_DIR/positions_mixed.npz}
POOL_POS=${POOL_POS:-$TASK_DIR/pool_positions.npz}
COMMON_FLAG=${COMMON_FLAG:-mix_common_760}

ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
LOG=${LOG:-$REPO/outputs/logs/mixed_loss_3arm_20261202}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py
ANALYZE=$REPO/scripts/analysis/analyze_mixed_loss_3arm.py

NAME=double_fkl
STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

mkdir -p "$ROOT/eval" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

log "DOUBLE_FKL REPO=$REPO ROOT=$ROOT"

# --- train -----------------------------------------------------------------
out=$ROOT/$NAME/train
if [ -f "$out/step_0200/model.safetensors" ] || [ -f "$out/step_0200/pytorch_model.bin" ]; then
  log "SKIP train $NAME (checkpoint exists)"
else
  log "TRAIN $NAME (loss=fkl on $COMMON_FLAG)"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$COMMON_FLAG" --loss fkl \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$out" > "$LOG/${NAME}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$out/step_0200" ]; then
    log "TRAIN FAILED $NAME rc=$rc"; tail -40 "$LOG/${NAME}_train.log"; exit 4
  fi
  log "TRAIN DONE $NAME"
fi

# --- eval ------------------------------------------------------------------
PER=$ROOT/eval/per_arm
mkdir -p "$PER"
ckpt=$ROOT/$NAME/train/step_0200
[ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; exit 5; }

run_eval() {
  local tag=$1 out_f=$2 logf=$3; shift 3
  if [ -s "$out_f" ]; then log "SKIP $tag $NAME (exists)"; return 0; fi
  log "EVAL $tag $NAME"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out_f" ]; then
    log "EVAL FAILED $tag $NAME rc=$rc"; tail -40 "$logf"; return 1
  fi
  log "DONE $tag $NAME"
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

# --- merge all four arms ---------------------------------------------------
log "MERGE per-arm eval outputs (4 arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" \
  --arms benefit reverse half double_fkl \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals_4arm.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/merge_evals_4arm.log"; exit 7; fi

# --- analysis --------------------------------------------------------------
log "ANALYZE mixed-loss 4 arms"
"$PY" -I "$ANALYZE" \
  --root "$ROOT" --task-dir "$TASK_DIR" \
  --joint4-root "$REPO/outputs/bal_joint4_20261129" \
  --out-dir "$ROOT/analysis" > "$LOG/analyze_mixed_4arm.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze_mixed_4arm.log"; exit 8; fi

touch "$ROOT/QUEUE_DONE_DOUBLE_FKL"
log "DOUBLE_FKL DONE: $ROOT/QUEUE_DONE_DOUBLE_FKL"
