#!/bin/bash
# dyn_mixed experiment (2026-12-08): train on the FULL pool (86,803
# positions), assigning FKL to "heavy" positions and RKL to the rest, where
# "heavy" is recomputed EVERY STEP from the current training forward.
# Two arms:
#   dynmixed      heavy -> FKL, rest -> RKL
#   dynmixed_rev  heavy -> RKL, rest -> FKL   (reversed control)
# Both weights are kept.
#
# Token conflict (exact closed form): lr=log(ps/pt), RKL=sum ps*lr;
#   token conflicts  <=>  0 < lr < RKL - margin
# (aF=ps-pt, aR=ps*(lr-RKL); lr>0 => aF>0, RKL-lr>margin => aR away from the
# sign-noise boundary).  Position conflict mass = sum of ps over conflict
# tokens; heavy iff mass > --dyn-heavy-mass.
# Defaults: margin 0.05, heavy-mass 0.5 (base calibration: FKL positions
# ~3.1% of the pool for the normal arm; margin 0 reproduces the 12-05
# top-64 mass, corr 1.0).
#
# Eval: position-level KL only (pool / student heldout / teacher trajectories);
# NO aime/benchmark generation.  Auto-shutdown is a separate watcher.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

SRC=${SRC:-$REPO/tasks/mass_select_20261205}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$SRC/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$SRC/selected_repl_64.json}
POOL_POS=${POOL_POS:-$SRC/pool_positions.npz}

ROOT=${ROOT:-$REPO/outputs/dynmixed_20261208}
LOG=${LOG:-$REPO/outputs/logs/dynmixed_20261208}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT=$REPO/scripts/analysis/eval_holdout_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER=$REPO/scripts/analysis/eval_teacher_eval_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
MERGE=$REPO/scripts/analysis/merge_per_arm_evals.py
ANALYZE=$REPO/scripts/analysis/analyze_dynmixed_20261208.py

STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
HEAVY_MASS=${HEAVY_MASS:-0.5}
MARGIN=${MARGIN:-0.05}
ARMS=(
  "dynmixed 0"
  "dynmixed_rev 1"
)

mkdir -p "$ROOT/eval/per_arm" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

missing=0
for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" \
         "$SELECTED_TRAIN" "$SELECTED_HELDOUT" "$POOL_POS"; do
  [ -e "$f" ] || { log "MISSING: $f"; missing=1; }
done
[ "$missing" -eq 0 ] || { log "preflight failed"; exit 2; }
if ! nvidia-smi -L >/dev/null 2>&1; then
  log "no GPU detected"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
# two full checkpoints (~3.3G each) + eval npz
[ "${avail:-0}" -ge 8 ] || { log "only ${avail}G free"; exit 2; }

for spec in "${ARMS[@]}"; do
  read -r arm rev <<< "$spec"
  CKPT=$(printf "%s/%s/train/step_%04d" "$ROOT" "$arm" "$STEPS")
  if [ -f "$CKPT/model.safetensors" ] || \
     [ -f "$CKPT/pytorch_model.bin" ]; then
    log "SKIP train $arm (checkpoint exists)"
    continue
  fi
  extra=()
  [ "$rev" -eq 1 ] && extra=(--dyn-reverse)
  log "TRAIN $arm steps=$STEPS loss=dyn_mixed rev=$rev heavy_mass=$HEAVY_MASS margin=$MARGIN"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" --all-positions \
    --loss dyn_mixed --dyn-heavy-mass "$HEAVY_MASS" --dyn-margin "$MARGIN" \
    "${extra[@]}" --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --out-dir "$ROOT/$arm/train" > "$LOG/${arm}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$CKPT/model.safetensors" ]; then
    log "TRAIN FAILED $arm rc=$rc"; tail -40 "$LOG/${arm}_train.log"
    touch "$ROOT/QUEUE_FAIL"; exit 4
  fi
  log "TRAIN DONE $arm"
done

PER=$ROOT/eval/per_arm
run_eval() {  # tag out logfile cmd...
  local tag=$1 out=$2 logf=$3
  shift 3
  if [ -s "$out" ]; then log "SKIP $tag (exists)"; return 0; fi
  log "EVAL $tag"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
    log "EVAL FAILED $tag rc=$rc"; tail -40 "$logf"
    touch "$ROOT/QUEUE_FAIL"; return 1
  fi
  return 0
}

ARMS_DONE=()
for spec in "${ARMS[@]}"; do
  read -r arm rev <<< "$spec"
  CKPT=$(printf "%s/%s/train/step_%04d" "$ROOT" "$arm" "$STEPS")
  [ -d "$CKPT" ] || { log "missing checkpoint $CKPT"; touch "$ROOT/QUEUE_FAIL"; exit 5; }
  ARMS_DONE+=("$arm")

  run_eval "pool_$arm" "$PER/pool_${arm}.npz" "$LOG/pool_${arm}.log" \
    "$PY" -I "$EVAL_POOL" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POOL_POS" --models "base=$BASE" "$arm=$CKPT" \
    --teacher-path "$TEACHER" --device cuda \
    --max-response 7168 --segment 2048 --chunk 128 \
    --out "$PER/pool_${arm}.npz" || exit 6

  run_eval "holdout_$arm" "$PER/holdout_${arm}.json" "$LOG/holdout_${arm}.log" \
    "$PY" -I "$EVAL_HOLDOUT" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$arm=$CKPT" --teacher-path "$TEACHER" \
    --device cuda --chunk 64 \
    --out "$PER/holdout_${arm}.json" || exit 6

  run_eval "holdout_pos_$arm" "$PER/holdout_pos_${arm}.npz" \
    "$LOG/holdout_pos_${arm}.log" \
    "$PY" -I "$EVAL_HOLDOUT_POS" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$arm=$CKPT" --teacher-path "$TEACHER" \
    --device cuda --chunk 128 \
    --out "$PER/holdout_pos_${arm}.npz" || exit 6

  run_eval "teacher_$arm" "$PER/teacher_eval_${arm}.json" \
    "$LOG/teacher_eval_${arm}.log" \
    "$PY" -I "$EVAL_TEACHER" \
    --models "base=$BASE" "$arm=$CKPT" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 --chunk 64 \
    --out "$PER/teacher_eval_${arm}.json" || exit 6

  run_eval "teacher_pos_$arm" "$PER/teacher_pos_${arm}.npz" \
    "$LOG/teacher_pos_${arm}.log" \
    "$PY" -I "$EVAL_TEACHER_POS" \
    --models "base=$BASE" "$arm=$CKPT" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 \
    --out "$PER/teacher_pos_${arm}.npz" || exit 6
done

log "MERGE (${ARMS_DONE[*]})"
"$PY" -I "$MERGE" --per-arm-dir "$PER" --arms "${ARMS_DONE[@]}" \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -40 "$LOG/merge_evals.log"; touch "$ROOT/QUEUE_FAIL"; exit 7
fi

log "ANALYZE"
"$PY" -I "$ANALYZE" --root "$ROOT" > "$LOG/analyze.log" 2>&1 || \
  log "ANALYZE rc=$? (non-blocking)"

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
