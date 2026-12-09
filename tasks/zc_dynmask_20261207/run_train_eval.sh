#!/bin/bash
# dynamic zero-conflict mask experiment (2026-12-07): 100 steps, RKL/FKL,
# static vs dynamic mask (dynamic = every 10 steps drop masked positions
# that have grown sign-reversed tokens in the top-64 force set).
# Question: is the FKL-arm teacher-side RKL rise (seesaw) caused by
# training positions that STOPPED being zero-conflict (mask stale), or is
# it loss-intrinsic?  Static arms double as step-100 controls (none exist:
# original zeroconf arms were 200/600 steps).
# Candidates/data/protocol identical to tasks/zeroconf_20261206
# (flag zeroconf_760, 520 positions, lr 3e-6, bs 64, seed 0).
#
# Prereq: GPU machine (preflight below).  Analyzer
# scripts/analysis/analyze_zc_dynmask_20261207.py must be smoke-tested
# BEFORE launching (checklist 2026-12-07).
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

SRC=${SRC:-$REPO/tasks/zeroconf_20261206}
POSITIONS=${POSITIONS:-$SRC/positions.npz}
FLAG=${FLAG:-zeroconf_760}
POOL_POS=${POOL_POS:-$SRC/pool_positions.npz}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$SRC/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$SRC/selected_repl_64.json}

TASK_DIR=${TASK_DIR:-$REPO/tasks/zc_dynmask_20261207}
ROOT=${ROOT:-$REPO/outputs/zc_dynmask_20261207}
LOG=${LOG:-$REPO/outputs/logs/zc_dynmask_20261207}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py

STEPS=${STEPS:-100}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
CKPT_TAG=$(printf "step_%04d" "$STEPS")
# name / refresh (0 = static mask) / loss
ARMS=(
  "zcst_rkl 0 rkl"
  "zcst_fkl 0 fkl"
  "zcdyn_rkl 10 rkl"
  "zcdyn_fkl 10 fkl"
)

mkdir -p "$ROOT/eval" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

missing=0
for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" \
         "$SELECTED_TRAIN" "$SELECTED_HELDOUT" "$POSITIONS" "$POOL_POS"; do
  [ -e "$f" ] || { log "MISSING: $f"; missing=1; }
done
[ "$missing" -eq 0 ] || { log "preflight failed"; exit 2; }

if ! nvidia-smi -L >/dev/null 2>&1; then
  log "no GPU detected (无卡模式?); reboot with GPU before launching"
  exit 3
fi

# --- train -----------------------------------------------------------------
for spec in "${ARMS[@]}"; do
  read -r name refresh loss <<< "$spec"
  out=$ROOT/$name/train
  if [ -f "$out/$CKPT_TAG/model.safetensors" ] || \
     [ -f "$out/$CKPT_TAG/pytorch_model.bin" ]; then
    log "SKIP train $name (checkpoint exists)"
    continue
  fi
  log "TRAIN $name loss=$loss refresh=$refresh"
  extra=()
  [ "$refresh" -gt 0 ] && extra=(--zc-refresh "$refresh"
    --zc-minforce-frac 0.05 --zc-afr-frac 0.05)  # robust gate, see TASKS.md
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$FLAG" --loss "$loss" \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$out" "${extra[@]}" > "$LOG/${name}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$out/$CKPT_TAG" ]; then
    log "TRAIN FAILED $name rc=$rc"
    tail -40 "$LOG/${name}_train.log"
    touch "$ROOT/QUEUE_FAIL"
    exit 4
  fi
  if [ "$refresh" -gt 0 ]; then
    grep -c "zc refresh" "$LOG/${name}_train.log" >/dev/null || {
      log "TRAIN SUSPICIOUS $name: no zc refresh lines"; }
  fi
  log "TRAIN DONE $name"
done

# --- eval (per arm) --------------------------------------------------------
PER=$ROOT/eval/per_arm
mkdir -p "$PER"

run_eval() {  # tag name out logfile cmd...
  local tag=$1 name=$2 out=$3 logf=$4
  shift 4
  if [ -s "$out" ]; then log "SKIP $tag $name (exists)"; return 0; fi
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

ARMS_NAMES=()
for spec in "${ARMS[@]}"; do
  read -r name _ <<< "$spec"
  ARMS_NAMES+=("$name")
  ckpt=$ROOT/$name/train/$CKPT_TAG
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

log "ANALYZE (dynamic-mask report)"
"$PY" -I "$REPO/scripts/analysis/analyze_zc_dynmask_20261207.py" \
  --root "$ROOT" > "$LOG/analyze.log" 2>&1 || \
  log "ANALYZE rc=$? (non-blocking, eval npz kept)"

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
