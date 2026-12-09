#!/bin/bash
# zeroconf extension v2 (2026-12-06 night, after the seg-chain crash):
# ONE continuous 600-step run per arm from BASE (same seed/lr/bs/data),
# saving at steps 300/400/500 (+final 600); after training, each
# checkpoint is evaluated (pool / holdout_pos / teacher_pos) and then
# deleted -- only the 600-step final is kept.  The 200-step anchor in the
# dynamics tables stays the ORIGINAL merged 200-step evals (same protocol:
# base -> 200 steps, same seed).
#
# v1 crashed because seg1 weights were deleted before seg2 consumed them
# (init-from-prev); this version has no inter-run dependency.
# Markers: QUEUE_DONE_EXT / QUEUE_FAIL_EXT.  NO shutdown scheduled.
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
POOL_POS=${POOL_POS:-$TASK_DIR/pool_positions.npz}

ROOT=${ROOT:-$REPO/outputs/zeroconf_20261206}
LOG=${LOG:-$REPO/outputs/logs/zeroconf_20261206}
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HOLDOUT_POS=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TEACHER_POS=$REPO/scripts/analysis/eval_teacher_position_kl.py
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

mkdir -p "$ROOT/eval/ext" "$LOG"
MANIFEST=$LOG/deleted_weights_manifest_ext_20261206.txt
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/ext_queue.log"; }

# --- cleanup from the crashed v1 chain -------------------------------------
# guarded: v2.1 relaunch must NOT wipe the completed rkl 600-step training
rm -f "$ROOT/QUEUE_FAIL_EXT" "$ROOT/QUEUE_DONE_EXT"
if [ ! -d "$ROOT/zeroconf_rkl/train_ext/run1/step_0600" ]; then
  rm -rf "$ROOT/zeroconf_rkl/train_ext"
  rm -f "$ROOT/eval/ext/pool_zeroconf_rkl_s300.npz" \
        "$ROOT/eval/ext/holdout_pos_zeroconf_rkl_s300.npz" \
        "$ROOT/eval/ext/teacher_pos_zeroconf_rkl_s300.npz"
fi
if [ -f "$ROOT/zeroconf_fkl/train/step_0200/model.safetensors" ]; then
  ls -la "$ROOT/zeroconf_fkl/train/step_0200/model.safetensors" >> "$MANIFEST"
  rm "$ROOT/zeroconf_fkl/train/step_0200/model.safetensors" && \
    echo "deleted: fkl step_0200 (200-step evals merged; v2 retrains from BASE)" >> "$MANIFEST"
  log "deleted fkl step_0200 weights"
fi

for f in "$BASE/config.json" "$TEACHER/config.json" "$DATA" \
         "$SELECTED_TRAIN" "$SELECTED_HELDOUT" "$POOL_POS"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 2; }
done
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU \
  || { log "no GPU"; exit 3; }

run_eval() {  # tag out logfile cmd...
  local tag=$1 out=$2 logf=$3
  shift 3
  if [ -s "$out" ]; then log "SKIP $tag (exists)"; return 0; fi
  log "EVAL $tag"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
    log "EVAL FAILED $tag rc=$rc"; tail -30 "$logf"
    touch "$ROOT/QUEUE_FAIL_EXT"; return 1
  fi
  return 0
}

for arm in zeroconf_rkl zeroconf_fkl; do
  loss=${arm##*_}
  run=$ROOT/$arm/train_ext/run1
  if [ ! -d "$run/step_0600" ]; then
    log "TRAIN $arm fresh 600 steps (saves at 300/400/500+final)"
    "$PY" -I "$TRAIN" \
      --data "$DATA" --selected "$SELECTED_TRAIN" \
      --positions-npz "$TASK_DIR/positions.npz" --flag zeroconf_760 \
      --loss "$loss" --model-path "$BASE" --teacher-path "$TEACHER" \
      --steps 600 --save-steps "300,400,500" \
      --lr "$LR" --batch-size "$BS" --seed "$SEED" \
      --out-dir "$run" > "$LOG/${arm}_ext600.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || [ ! -d "$run/step_0600" ]; then
      log "TRAIN FAILED $arm rc=$rc"; tail -30 "$LOG/${arm}_ext600.log"
      touch "$ROOT/QUEUE_FAIL_EXT"; exit 5
    fi
    log "TRAIN DONE $arm"
  fi
  for cum in 300 400 500 600; do
    ckpt=$run/step_0$cum   # trainer saves zero-padded step_0300..step_0600
    tag="$arm@cum$cum"
    run_eval "pool_$tag" "$ROOT/eval/ext/pool_${arm}_s${cum}.npz" \
      "$LOG/pool_${arm}_s${cum}.log" \
      "$PY" -I "$EVAL_POOL" --data "$DATA" --selected "$SELECTED_TRAIN" \
        --positions-npz "$POOL_POS" --models "base=$BASE" "$arm=$ckpt" \
        --teacher-path "$TEACHER" --device cuda \
        --max-response 7168 --segment 2048 --chunk 128 \
        --out "$ROOT/eval/ext/pool_${arm}_s${cum}.npz" || exit 6
    run_eval "holdout_pos_$tag" \
      "$ROOT/eval/ext/holdout_pos_${arm}_s${cum}.npz" \
      "$LOG/holdout_pos_${arm}_s${cum}.log" \
      "$PY" -I "$EVAL_HOLDOUT_POS" --data "$DATA" \
        --selected "$SELECTED_HELDOUT" \
        --models "base=$BASE" "$arm=$ckpt" --teacher-path "$TEACHER" \
        --device cuda --chunk 128 \
        --out "$ROOT/eval/ext/holdout_pos_${arm}_s${cum}.npz" || exit 6
    run_eval "teacher_pos_$tag" \
      "$ROOT/eval/ext/teacher_pos_${arm}_s${cum}.npz" \
      "$LOG/teacher_pos_${arm}_s${cum}.log" \
      "$PY" -I "$EVAL_TEACHER_POS" --models "base=$BASE" "$arm=$ckpt" \
        --teacher-path "$TEACHER" --device cuda --max-response 16384 \
        --out "$ROOT/eval/ext/teacher_pos_${arm}_s${cum}.npz" || exit 6
    if [ "$cum" -lt 600 ] && [ -f "$ckpt/model.safetensors" ]; then
      ls -la "$ckpt/model.safetensors" >> "$MANIFEST"
      rm "$ckpt/model.safetensors" && \
        echo "deleted: $ckpt/model.safetensors (eval done)" >> "$MANIFEST"
    fi
  done
  log "arm $arm done (final kept: $run/step_0600)"
done

touch "$ROOT/QUEUE_DONE_EXT"
log "ALL DONE: $ROOT/QUEUE_DONE_EXT"
