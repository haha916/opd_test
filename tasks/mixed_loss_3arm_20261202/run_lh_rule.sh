#!/bin/bash
# Round 2: only change direction *within* LH, with HL fixed to FKL.
#
# The 380 LH positions are split at the median of p_T(student top-1) into
# 190 high-support and 190 low-support positions.  Two paired arms:
#   lh_rule     : HL=FKL; LH high-pT -> RKL, LH low-pT -> FKL
#   lh_rule_rev : HL=FKL; LH high-pT -> FKL, LH low-pT -> RKL
# Both arms have 570 FKL / 190 RKL positions, so the paired contrast isolates
# the direction of the rule.
#
# Same protocol as the earlier arms (200 steps / lr 3e-6 / bs 64 / seed 0).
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
POSITIONS=${POSITIONS:-$TASK_DIR/positions_lh_rule.npz}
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

ARMS=( "lh_rule mix_fkl_lh_rule" "lh_rule_rev mix_fkl_lh_rule_rev" )
STEPS=${STEPS:-200}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}

mkdir -p "$ROOT/eval" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

log "LH_RULE REPO=$REPO ROOT=$ROOT"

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
    log "TRAIN FAILED $name rc=$rc"; tail -40 "$LOG/${name}_train.log"; exit 4
  fi
  log "TRAIN DONE $name"
done

PER=$ROOT/eval/per_arm
mkdir -p "$PER"
run_eval() {
  local tag=$1 name=$2 out_f=$3 logf=$4; shift 4
  if [ -s "$out_f" ]; then log "SKIP $tag $name (exists)"; return 0; fi
  log "EVAL $tag $name"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out_f" ]; then
    log "EVAL FAILED $tag $name rc=$rc"; tail -40 "$logf"; return 1
  fi
  log "DONE $tag $name"
}

for spec in "${ARMS[@]}"; do
  read -r name fklflag <<< "$spec"
  ckpt=$ROOT/$name/train/step_0200
  [ -d "$ckpt" ] || { log "missing checkpoint $ckpt"; exit 5; }

  run_eval pool "$name" "$PER/pool_${name}.npz" "$LOG/pool_${name}.log" \
    "$PY" -I "$EVAL_POOL" \
    --data "$DATA" --selected "$SELECTED_TRAIN" \
    --positions-npz "$POOL_POS" --models "base=$BASE" "$name=$ckpt" \
    --teacher-path "$TEACHER" --device cuda \
    --max-response 7168 --segment 2048 --chunk 128 \
    --out "$PER/pool_${name}.npz" || exit 6

  run_eval holdout "$name" "$PER/holdout_${name}.json" "$LOG/holdout_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 64 \
    --out "$PER/holdout_${name}.json" || exit 6

  run_eval holdout_pos "$name" "$PER/holdout_pos_${name}.npz" "$LOG/holdout_pos_${name}.log" \
    "$PY" -I "$EVAL_HOLDOUT_POS" \
    --data "$DATA" --selected "$SELECTED_HELDOUT" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --chunk 128 \
    --out "$PER/holdout_pos_${name}.npz" || exit 6

  run_eval teacher "$name" "$PER/teacher_eval_${name}.json" "$LOG/teacher_eval_${name}.log" \
    "$PY" -I "$EVAL_TEACHER" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 --chunk 64 \
    --out "$PER/teacher_eval_${name}.json" || exit 6

  run_eval teacher_pos "$name" "$PER/teacher_pos_${name}.npz" "$LOG/teacher_pos_${name}.log" \
    "$PY" -I "$EVAL_TEACHER_POS" \
    --models "base=$BASE" "$name=$ckpt" --teacher-path "$TEACHER" \
    --device cuda --max-response 16384 \
    --out "$PER/teacher_pos_${name}.npz" || exit 6
done

log "MERGE per-arm eval outputs (6 arms)"
"$PY" -I "$MERGE" --per-arm-dir "$PER" \
  --arms benefit reverse half double_fkl lh_rule lh_rule_rev \
  --out-dir "$ROOT/eval" > "$LOG/merge_evals_6arm.log" 2>&1
rc=$?
log "MERGE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/merge_evals_6arm.log"; exit 7; fi

log "ANALYZE mixed-loss 6 arms"
"$PY" -I "$ANALYZE" \
  --root "$ROOT" --task-dir "$TASK_DIR" \
  --joint4-root "$REPO/outputs/bal_joint4_20261129" \
  --out-dir "$ROOT/analysis" > "$LOG/analyze_mixed_6arm.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then tail -40 "$LOG/analyze_mixed_6arm.log"; exit 8; fi

touch "$ROOT/QUEUE_DONE_LH_RULE"
log "LH_RULE DONE: $ROOT/QUEUE_DONE_LH_RULE"
