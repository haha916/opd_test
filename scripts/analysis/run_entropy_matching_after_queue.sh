#!/bin/bash
# Entropy-matching extra pass, started automatically after the mixed-loss
# 3-arm queue finishes (QUEUE_DONE).
#
# For pool / heldout / teacher trajectories it records post-training full-vocab
# student entropy at teacher-high-entropy positions (H_T > 1), then compares
# |H_S - H_T| across the available checkpoints.
#
# Available checkpoints: base, hl_rkl, hl_fkl, lh_rkl, lh_fkl (joint4 refs)
# and benefit, reverse, half (mixed-loss run).  HH/LL weights were removed.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}

QUEUE_DONE=${QUEUE_DONE:-$REPO/outputs/mixed_loss_3arm_20261202/QUEUE_DONE}
OUT=${OUT:-$REPO/outputs/bal_joint4_20261129/entropy_matching}
LOG=${LOG:-$REPO/outputs/logs/entropy_matching_20261202}
EVAL=$REPO/scripts/analysis/eval_entropy_at_positions.py
ANALYZE=$REPO/scripts/analysis/analyze_entropy_matching.py
DATA=$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl
SEL_TRAIN=$REPO/tasks/balanced_quadrants_20261128/selected_64.json
SEL_HELDOUT=$REPO/tasks/balanced_quadrants_20261128/selected_repl_64.json
POOL_POS=$REPO/tasks/balanced_quadrants_20261128/positions.npz
HOLDOUT_POS=$REPO/outputs/bal_joint4_20261129/eval/holdout_position_kl.npz

mkdir -p "$OUT" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for $QUEUE_DONE"
for _ in $(seq 1 480); do
  [ -f "$QUEUE_DONE" ] && break
  sleep 60
done
if [ ! -f "$QUEUE_DONE" ]; then
  log "QUEUE_DONE not found after 8h; abort"
  exit 4
fi
log "queue done; starting entropy pass"

MODELS=(
  "base=$BASE"
  "hl_rkl=$REPO/outputs/bal_joint4_20261129/hl_rkl/train/step_0200"
  "hl_fkl=$REPO/outputs/bal_joint4_20261129/hl_fkl/train/step_0200"
  "lh_rkl=$REPO/outputs/bal_joint4_20261129/lh_rkl/train/step_0200"
  "lh_fkl=$REPO/outputs/bal_joint4_20261129/lh_fkl/train/step_0200"
  "benefit=$REPO/outputs/mixed_loss_3arm_20261202/benefit/train/step_0200"
  "reverse=$REPO/outputs/mixed_loss_3arm_20261202/reverse/train/step_0200"
  "half=$REPO/outputs/mixed_loss_3arm_20261202/half/train/step_0200"
)

missing=0
for spec in "${MODELS[@]}"; do
  p=${spec#*=}
  if [ ! -e "$p/config.json" ]; then
    log "MISSING checkpoint: $spec"
    missing=1
  fi
done
[ "$missing" -eq 0 ] || { log "preflight failed"; exit 2; }

# teacher rows were concatenated in the eval_teacher_position_kl order
if [ ! -s "$OUT/teacher_rows.jsonl" ] || [ ! -s "$OUT/teacher_all_selected.json" ]; then
  log "building teacher combined rows"
  "$PY" -I - <<PYEOF
import glob, json
paths = sorted(glob.glob("$REPO/scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl"))
out = "$OUT/teacher_rows.jsonl"
n = 0
with open(out, "w") as f:
    for p in paths:
        for line in open(p):
            f.write(line); n += 1
json.dump(list(range(n)), open("$OUT/teacher_all_selected.json", "w"))
print("teacher rows", n)
PYEOF
fi

run_eval () {
  local out=$1 logf=$2; shift 2
  if [ -s "$out" ]; then log "SKIP $(basename "$out")"; return 0; fi
  log "RUN $(basename "$out")"
  "$@" > "$logf" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
    log "FAILED $(basename "$out") rc=$rc"; tail -30 "$logf"; return 1
  fi
  log "DONE $(basename "$out")"
}

run_eval "$OUT/pool_entropy.npz" "$LOG/pool_entropy.log" \
  "$PY" -I "$EVAL" \
  --positions-npz "$POOL_POS" --data "$DATA" --selected "$SEL_TRAIN" \
  --models "${MODELS[@]}" --teacher-path "$TEACHER" --device cuda \
  --teacher-high-threshold 1.0 --out "$OUT/pool_entropy.npz" || exit 5

run_eval "$OUT/heldout_entropy.npz" "$LOG/heldout_entropy.log" \
  "$PY" -I "$EVAL" \
  --positions-npz "$HOLDOUT_POS" --data "$DATA" --selected "$SEL_HELDOUT" \
  --models "${MODELS[@]}" --teacher-path "$TEACHER" --device cuda \
  --teacher-high-threshold 1.0 --out "$OUT/heldout_entropy.npz" || exit 5

run_eval "$OUT/teacher_entropy.npz" "$LOG/teacher_entropy.log" \
  "$PY" -I "$EVAL" \
  --data "$OUT/teacher_rows.jsonl" --selected "$OUT/teacher_all_selected.json" \
  --models "${MODELS[@]}" --teacher-path "$TEACHER" --device cuda \
  --max-response 16384 --chunk 64 --teacher-high-threshold 1.0 \
  --out "$OUT/teacher_entropy.npz" || exit 5

log "ANALYZE entropy matching"
"$PY" -I "$ANALYZE" \
  --pool "$OUT/pool_entropy.npz" \
  --heldout "$OUT/heldout_entropy.npz" \
  --teacher "$OUT/teacher_entropy.npz" \
  --models base hl_rkl hl_fkl lh_rkl lh_fkl benefit reverse half \
  --pairs hl_rkl:hl_fkl lh_rkl:lh_fkl benefit:reverse benefit:half \
  --out-dir "$OUT" > "$LOG/analyze_entropy.log" 2>&1
rc=$?
log "ANALYZE rc=$rc"
if [ "$rc" -ne 0 ]; then
  tail -30 "$LOG/analyze_entropy.log"
  exit 6
fi

touch "$OUT/ENTROPY_DONE"
log "ENTROPY MATCHING DONE: $OUT/ENTROPY_DONE"
