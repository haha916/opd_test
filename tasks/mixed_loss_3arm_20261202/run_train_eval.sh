#!/bin/bash
# mixed-loss 3-arm run (2026-12-02)
#
# Same 760 positions (380 HL + 380 LH, fixed subsample of bal_joint4) in every
# arm; only the per-position FKL/RKL assignment differs:
#   benefit : HL->RKL, LH->FKL
#   reverse : HL->FKL, LH->RKL
#   half    : within each quadrant, random half FKL
#
# 200 steps / lr 3e-6 / bs 64 / seed 0, same base / teacher / selected_64 as
# the joint4 run.  Each arm is evaluated per-arm (pool / heldout / teacher),
# then merged and analysed.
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
CONFIG=${CONFIG:-$TASK_DIR/config.json}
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

STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

ARMS=(
  "benefit mix_fkl_benefit"
  "reverse mix_fkl_reverse"
  "half    mix_fkl_half"
)
ALL_ARMS=(benefit reverse half)

mkdir -p "$ROOT/eval" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

log "MIXED-LOSS 3ARM REPO=$REPO"
log "MIXED-LOSS 3ARM ROOT=$ROOT"
log "MIXED-LOSS 3ARM CONFIG=$CONFIG"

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

# --- train -----------------------------------------------------------------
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
    log "TRAIN FAILED $name rc=$rc"
    tail -40 "$LOG/${name}_train.log"
    exit 4
  fi
  log "TRAIN DONE $name"
done

# --- eval per arm ----------------------------------------------------------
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

for name in "${ALL_ARMS[@]}"; do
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

# --- merge 3 arms ----------------------------------------------------------
log "MERGE per-arm eval outputs (3 arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" --arms "${ALL_ARMS[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/merge_evals.log"
  exit 7
fi

# --- mixed-loss analysis ---------------------------------------------------
log "ANALYZE mixed-loss 3 arms"
"$PY" -I "$ANALYZE" \
  --root "$ROOT" \
  --task-dir "$TASK_DIR" \
  --joint4-root "$REPO/outputs/bal_joint4_20261129" \
  --out-dir "$ROOT/analysis" > "$LOG/analyze_mixed.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/analyze_mixed.log"
  exit 8
fi

touch "$ROOT/QUEUE_DONE"
log "MIXED-LOSS 3 ARMS DONE: $ROOT/QUEUE_DONE"
