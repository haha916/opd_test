#!/bin/bash
# short-step high-conflict experiment (2026-12-07): train ONLY on the
# heaviest-conflict positions (mass_hi_760) for 5 steps, RKL vs FKL,
# checkpoints at 1/2/5.  Motivation (user): FKL and RKL share the same
# optimum (the teacher), so at small step counts the two losses should move
# the student the same way; the seesaw/harm channels should only appear
# later.  This locates the onset of divergence.
#
# Protocol identical to tasks/mass_select_20261205 (same positions, lr 3e-6,
# bs 64, seed 0), so the 5-step endpoints are directly comparable with the
# existing 200-step mass_hi arms (same direction, tiny step count).
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

SRC=${SRC:-$REPO/tasks/mass_select_20261205}
POSITIONS=${POSITIONS:-$SRC/positions.npz}
FLAG=${FLAG:-mass_hi_760}
POOL_POS=${POOL_POS:-$SRC/pool_positions.npz}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$SRC/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$SRC/selected_repl_64.json}

ROOT=${ROOT:-$REPO/outputs/shortstep_conflict_20261207}
LOG=${LOG:-$REPO/outputs/logs/shortstep_conflict_20261207}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py

STEPS=${STEPS:-5}
SAVE_STEPS=${SAVE_STEPS:-1,2,5}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
EVAL_STEPS=${EVAL_STEPS:-1 2 5}
TEACHER_STEPS=${TEACHER_STEPS:-5}

ARMS=(
  "rkl rkl"
  "fkl fkl"
)

mkdir -p "$ROOT/eval/per_arm" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

missing=0
for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" \
         "$SELECTED_TRAIN" "$SELECTED_HELDOUT" "$POSITIONS" "$POOL_POS"; do
  [ -e "$f" ] || { log "MISSING: $f"; missing=1; }
done
[ "$missing" -eq 0 ] || { log "preflight failed"; exit 2; }
if ! nvidia-smi -L >/dev/null 2>&1; then
  log "no GPU detected; reboot with GPU before launching"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
# checkpoints are already on disk; this queue only writes small eval npz
# (~250M total), so 1G headroom is enough.
[ "${avail:-0}" -ge 1 ] || { log "only ${avail}G free"; exit 2; }

# --- train -----------------------------------------------------------------
for spec in "${ARMS[@]}"; do
  read -r name loss <<< "$spec"
  out=$ROOT/$name/train
  fin=$(printf "%s/step_%04d" "$out" "$STEPS")
  if [ -f "$fin/model.safetensors" ] || [ -f "$fin/pytorch_model.bin" ]; then
    log "SKIP train $name (final checkpoint exists)"
    continue
  fi
  log "TRAIN $name loss=$loss steps=$STEPS save=$SAVE_STEPS"
  "$PY" -I "$TRAIN" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POSITIONS" --flag "$FLAG" --loss "$loss" \
    --model-path "$BASE" --teacher-path "$TEACHER" \
    --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
    --save-steps "$SAVE_STEPS" --no-save-final --out-dir "$out" \
    > "$LOG/${name}_train.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -d "$fin" ]; then
    log "TRAIN FAILED $name rc=$rc"
    tail -40 "$LOG/${name}_train.log"
    touch "$ROOT/QUEUE_FAIL"
    exit 4
  fi
  log "TRAIN DONE $name"
done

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

PER=$ROOT/eval/per_arm
for spec in "${ARMS[@]}"; do
  read -r name loss <<< "$spec"
  for s in $EVAL_STEPS; do
    tag=$(printf "s%03d" "$s")
    ckpt=$(printf "%s/%s/train/step_%04d" "$ROOT" "$name" "$s")
    [ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; touch "$ROOT/QUEUE_FAIL"; exit 5; }

    run_eval "pool" "${name}_${tag}" "$PER/pool_${name}_${tag}.npz" \
      "$LOG/pool_${name}_${tag}.log" \
      "$PY" -I "$EVAL_POOL" \
      --data "$DATA" --selected "$SELECTED_TRAIN" \
      --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
      --teacher-path "$TEACHER" --device cuda \
      --max-response 7168 --segment 2048 --chunk 128 \
      --out "$PER/pool_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

    run_eval "holdout_pos" "${name}_${tag}" "$PER/holdout_pos_${name}_${tag}.npz" \
      "$LOG/holdout_pos_${name}_${tag}.log" \
      "$PY" -I "$EVAL_HOLDOUT_POS" \
      --data "$DATA" --selected "$SELECTED_HELDOUT" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --chunk 128 \
      --out "$PER/holdout_pos_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }
  done
  for s in $TEACHER_STEPS; do
    tag=$(printf "s%03d" "$s")
    ckpt=$(printf "%s/%s/train/step_%04d" "$ROOT" "$name" "$s")
    run_eval "teacher_pos" "${name}_${tag}" "$PER/teacher_pos_${name}_${tag}.npz" \
      "$LOG/teacher_pos_${name}_${tag}.log" \
      "$PY" -I "$EVAL_TEACHER_POS" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --max-response 16384 \
      --out "$PER/teacher_pos_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }
  done
done

log "ANALYZE (short-step report)"
"$PY" -I "$REPO/scripts/analysis/analyze_shortstep_conflict_20261207.py" \
  --root "$ROOT" --flag "$FLAG" > "$LOG/analyze.log" 2>&1 || \
  log "ANALYZE rc=$? (non-blocking, eval npz kept)"

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
