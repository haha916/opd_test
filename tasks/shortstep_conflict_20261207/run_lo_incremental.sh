#!/bin/bash
# short-step NON-heavy control (mass_lo_760), 2026-12-07.
# Same protocol as the mass_hi short-step arms (5 steps, lr 3e-6, bs 64,
# seed 0, checkpoints 1/2/5) so the heavy-vs-non-heavy SELECTION contrast
# can be read in the short-horizon "honeymoon" regime where FKL and RKL are
# still heading to the same optimum.
#
# Disk is tight: train one arm, eval all its checkpoints, then delete the
# checkpoints (eval npz kept; 5-step weights are cheap to retrain).
set -uo pipefail

REPO=${REPO:-/root/autodl-tmp/OPSD_OnPolicyDistillation}
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

SRC=${SRC:-$REPO/tasks/mass_select_20261205}
POSITIONS=${POSITIONS:-$SRC/positions.npz}
FLAG=${FLAG:-mass_lo_760}
POOL_POS=${POOL_POS:-$SRC/pool_positions.npz}
DATA=${DATA:-$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl}
SELECTED_TRAIN=${SELECTED_TRAIN:-$SRC/selected_64.json}
SELECTED_HELDOUT=${SELECTED_HELDOUT:-$SRC/selected_repl_64.json}

ROOT=${ROOT:-$REPO/outputs/shortstep_loconflict_20261207}
LOG=${LOG:-$REPO/outputs/logs/shortstep_loconflict_20261207}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py

STEPS=5
LR=3e-6
BS=64
SEED=0
EVAL_STEPS="1 2 5"

mkdir -p "$ROOT/eval/per_arm" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" \
         "$SELECTED_TRAIN" "$SELECTED_HELDOUT" "$POSITIONS" "$POOL_POS"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 2; }
done
if ! nvidia-smi -L >/dev/null 2>&1; then log "no GPU"; exit 3; fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
# one arm at a time: 3 checkpoints ~= 10G
[ "${avail:-0}" -ge 12 ] || { log "only ${avail}G free"; exit 2; }

run_eval() {
  local tag=$1 out=$2 logf=$3
  shift 3
  if [ -s "$out" ]; then log "SKIP $tag (exists)"; return 0; fi
  log "EVAL $tag"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
    log "EVAL FAILED $tag rc=$rc"; tail -40 "$logf"; return 1
  fi
  return 0
}

PER=$ROOT/eval/per_arm
for spec in "rkl rkl" "fkl fkl"; do
  read -r name loss <<< "$spec"
  out=$ROOT/$name/train
  fin=$(printf "%s/step_%04d" "$out" "$STEPS")
  if [ ! -f "$fin/model.safetensors" ] && [ ! -f "$fin/pytorch_model.bin" ]; then
    log "TRAIN $name loss=$loss flag=$FLAG"
    "$PY" -I "$TRAIN" \
      --data "$DATA" --selected "$SELECTED_TRAIN" \
      --positions-npz "$POSITIONS" --flag "$FLAG" --loss "$loss" \
      --model-path "$BASE" --teacher-path "$TEACHER" \
      --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
      --save-steps "1,2,5" --no-save-final --out-dir "$out" \
      > "$LOG/${name}_train.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || [ ! -f "$fin/model.safetensors" ]; then
      log "TRAIN FAILED $name rc=$rc"; tail -40 "$LOG/${name}_train.log"
      touch "$ROOT/QUEUE_FAIL"; exit 4
    fi
    log "TRAIN DONE $name"
  else
    log "SKIP train $name (checkpoint exists)"
  fi

  for s in $EVAL_STEPS; do
    tag=$(printf "s%03d" "$s")
    ckpt=$(printf "%s/%s/train/step_%04d" "$ROOT" "$name" "$s")
    run_eval "pool_${name}_${tag}" "$PER/pool_${name}_${tag}.npz" \
      "$LOG/pool_${name}_${tag}.log" \
      "$PY" -I "$EVAL_POOL" \
      --data "$DATA" --selected "$SELECTED_TRAIN" \
      --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
      --teacher-path "$TEACHER" --device cuda \
      --max-response 7168 --segment 2048 --chunk 128 \
      --out "$PER/pool_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }

    run_eval "holdout_pos_${name}_${tag}" "$PER/holdout_pos_${name}_${tag}.npz" \
      "$LOG/holdout_pos_${name}_${tag}.log" \
      "$PY" -I "$EVAL_HOLDOUT_POS" \
      --data "$DATA" --selected "$SELECTED_HELDOUT" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --chunk 128 \
      --out "$PER/holdout_pos_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }
  done
  for s in $EVAL_STEPS; do
    tag=$(printf "s%03d" "$s")
    ckpt=$(printf "%s/%s/train/step_%04d" "$ROOT" "$name" "$s")
    run_eval "teacher_pos_${name}_${tag}" "$PER/teacher_pos_${name}_${tag}.npz" \
      "$LOG/teacher_pos_${name}_${tag}.log" \
      "$PY" -I "$EVAL_TEACHER_POS" \
      --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
      --device cuda --max-response 16384 \
      --out "$PER/teacher_pos_${name}_${tag}.npz" || { touch "$ROOT/QUEUE_FAIL"; exit 6; }
  done

  log "REMOVE checkpoints $name (eval npz kept)"
  rm -rf "$out"/step_0001 "$out"/step_0002 "$out"/step_0005
done

log "ANALYZE (non-heavy short-step report)"
"$PY" -I "$REPO/scripts/analysis/analyze_shortstep_conflict_20261207.py" \
  --root "$ROOT" --flag "$FLAG" > "$LOG/analyze.log" 2>&1 || \
  log "ANALYZE rc=$? (non-blocking)"

touch "$ROOT/QUEUE_DONE"
log "ALL DONE: $ROOT/QUEUE_DONE"
