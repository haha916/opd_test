#!/bin/bash
# zero-conflict experiment (2026-12-06): train RKL vs FKL on STRICT
# zero-conflict positions (n_conflict==0: no sign-reversed token in the
# top-64 combined-force set; flag zeroconf_760, 520 positions --
# strata-matched to mass_hi_760 where supply allowed, HH/HL short).
# Motivation: post-hoc split of the mass_select LO arms shows the fkl-rkl
# local pair is +0.33 on strict-zero vs +0.29 on tiny-conflict subsets --
# the dedicated arms confirm on a clean set and add pool/heldout/teacher.
# Pipeline identical to tasks/mass_select_20261205 / joint4_paired_20261129
# (200 steps, lr 3e-6, bs 64, seed 0, same data/base/teacher/heldout).
#
# Prerequisite: free >=7GB on the data disk (delete mass_select weights,
# user-confirmed, before launching -- see PLAN_zh.md).
# A dedicated analyzer (analyze_zeroconf_20261206.py, CPU-only) must be
# written BEFORE launching; QUEUE_DONE is written with no analyzer step.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

TASK_DIR=${TASK_DIR:-$REPO/tasks/zeroconf_20261206}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$TASK_DIR/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$TASK_DIR/selected_repl_64.json}
POSITIONS=${POSITIONS:-$TASK_DIR/positions.npz}
CONFIG=${CONFIG:-$TASK_DIR/config.json}
POOL_POS=${POOL_POS:-$TASK_DIR/pool_positions.npz}

ROOT=${ROOT:-$REPO/outputs/zeroconf_20261206}
LOG=${LOG:-$REPO/outputs/logs/zeroconf_20261206}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py

STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

mkdir -p "$ROOT/eval" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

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
# name / flag / loss
ARMS=(
  "zeroconf_rkl zeroconf_760 rkl"
  "zeroconf_fkl zeroconf_760 fkl"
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
    touch "$ROOT/QUEUE_FAIL"
    exit 4
  fi
  log "TRAIN DONE $name"
done

# --- eval (per arm) --------------------------------------------------------
PER=$ROOT/eval/per_arm
mkdir -p "$PER"

ARMS_NAMES=()
for spec in "${ARMS[@]}"; do
  read -r name flag loss <<< "$spec"
  ARMS_NAMES+=("$name")
done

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
  [ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; touch "$ROOT/QUEUE_FAIL"; exit 5; }

  run_eval pool "$name" "$PER/pool_${name}.npz" "$LOG/pool_${name}.log" \
    "$PY" -I "$EVAL_POOL" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
    --teacher-path "$TEACHER" --device cuda \
    --max-response 7168 --segment 2048 --chunk 128 \
    --out "$PER/pool_${name}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

  run_eval holdout "$name" "$PER/holdout_${name}.json" \
    "$LOG/holdout_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 64 \
    --out "$PER/holdout_${name}.json" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

  run_eval holdout_pos "$name" "$PER/holdout_pos_${name}.npz" \
    "$LOG/holdout_pos_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT_POS" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 128 \
    --out "$PER/holdout_pos_${name}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

  run_eval teacher "$name" "$PER/teacher_eval_${name}.json" \
    "$LOG/teacher_eval_${name}.log" \
    "$PY" -I "$EVAL_TEACHER" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 --chunk 64 \
    --out "$PER/teacher_eval_${name}.json" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

  run_eval teacher_pos "$name" "$PER/teacher_pos_${name}.npz" \
    "$LOG/teacher_pos_${name}.log" \
    "$PY" -I "$EVAL_TEACHER_POS" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 \
    --out "$PER/teacher_pos_${name}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }
done

log "MERGE per-arm eval outputs"
"$PY" -I "$MERGE" --per-arm-dir "$PER" --arms "${ARMS_NAMES[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/merge_evals.log"
  touch "$ROOT/QUEUE_FAIL"
  exit 7
fi

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
