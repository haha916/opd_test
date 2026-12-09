#!/bin/bash
# heldout_newq_20261209: generate student rollouts on NEW questions (DAPO-newq
# + evalset) and evaluate every available arm checkpoint with per-position
# full-vocab RKL/FKL.  NEEDS A GPU IMAGE (vLLM + transformers).
#
# Path switching across images -- override via env, defaults are this image:
#   BASE_MODEL   student used for generation AND the eval baseline
#                (default /root/autodl-tmp/models/models/Qwen3-1.7B;
#                 Colab: /content/models/Qwen3-1.7B)
#   TEACHER_PATH teacher (default /root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507)
#   ARMS         "name=path name=path ..." checkpoints to evaluate; the
#                default below only covers weights that exist on THIS image.
#                On the image holding the joint4 / bal_quad / mixed backups,
#                export ARMS accordingly (see PLAN_zh.md table).
#   PY           python interpreter (default /root/miniconda3/envs/verl_opd/bin/python)
#
# Stages are idempotent: existing artifacts are skipped; markers
#   tasks/heldout_newq_20261209/GEN_DONE, EVAL_DONE, QUEUE_DONE.
#
# Usage:
#   bash tasks/heldout_newq_20261209/run_gen_eval.sh                # all stages
#   STAGE=gen bash tasks/heldout_newq_20261209/run_gen_eval.sh      # only generation
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root

TASK=tasks/heldout_newq_20261209
PY=${PY:-/root/miniconda3/envs/verl_opd/bin/python}
BASE_MODEL=${BASE_MODEL:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER_PATH=${TEACHER_PATH:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}
STAGE=${STAGE:-all}
N_NEWQ=${N_NEWQ:-4}          # rollouts per DAPO question
N_EVAL=${N_EVAL:-2}          # rollouts per benchmark question
DEVICE=${DEVICE:-cuda}       # cpu possible but very slow
THREADS=${THREADS:-12}
STAGE=${STAGE:-all}

ARMS=${ARMS:-"dynmixed=outputs/dynmixed_20261208/dynmixed/train/step_0200 \
dynmixed_rev=outputs/dynmixed_20261208/dynmixed_rev/train/step_0200 \
zc_rkl600=outputs/zeroconf_20261206/zeroconf_rkl/train_ext/run1/step_0600 \
zc_fkl600=outputs/zeroconf_20261206/zeroconf_fkl/train_ext/run1/step_0600"}

mkdir -p "$TASK/eval" "$TASK/logs"

log(){ echo "[$(date +%H:%M:%S)] $*"; }

# ---------- stage 0: question selection (CPU, cheap) ------------------------
if [ ! -f "$TASK/questions_newq.json" ] || [ ! -f "$TASK/questions_evalset.json" ]; then
  log "stage0: selecting new questions"
  "$PY" -I "$TASK/select_new_questions.py" --out-dir "$TASK" || exit 1
else
  log "stage0: questions already selected, skip"
fi

# ---------- stage 1: rollout generation (GPU) -------------------------------
if [ "$STAGE" = all ] || [ "$STAGE" = gen ]; then
  gen_ok=1
  "$PY" -I scripts/analysis/gen_newq_heldout_rollouts.py \
      --model-path "$BASE_MODEL" \
      --questions "$TASK/questions_newq.json" --set dapo_newq \
      --n-samples "$N_NEWQ" --out "$TASK/rollouts_dapo_newq.jsonl" \
      > "$TASK/logs/gen_dapo_newq.log" 2>&1 || gen_ok=0
  "$PY" -I scripts/analysis/gen_newq_heldout_rollouts.py \
      --model-path "$BASE_MODEL" \
      --questions "$TASK/questions_evalset.json" --set evalset \
      --n-samples "$N_EVAL" --out "$TASK/rollouts_evalset.jsonl" \
      > "$TASK/logs/gen_evalset.log" 2>&1 || gen_ok=0
  if [ "$gen_ok" = 1 ] && [ -f "$TASK/rollouts_dapo_newq.jsonl" ] \
     && [ -f "$TASK/rollouts_evalset.jsonl" ]; then
    touch "$TASK/GEN_DONE"; log "stage1: GEN_DONE"
  else
    log "stage1: generation FAILED -- see $TASK/logs/gen_*.log"; exit 1
  fi
fi
[ "$STAGE" = gen ] && exit 0

# ---------- stage 2: per-arm position-KL evaluation --------------------------
set_names="dapo_newq evalset"
for name in $ARMS; do
  arm=${name%%=*}; path=${name#*=}
  if [ ! -d "$path" ] && [ ! -f "$path" ]; then
    log "arm $arm: missing checkpoint $path -- SKIP (switch image or fix ARMS)"
    continue
  fi
  for setn in $set_names; do
    roll="$TASK/rollouts_$setn.jsonl"
    sel="$TASK/selected_${setn}_all.json"
    [ -f "$roll" ] || { log "missing $roll -- run gen first"; exit 1; }
    out="$TASK/eval/${setn}__$arm.npz"
    if [ -f "$out" ]; then log "eval $setn/$arm: exists, skip"; continue; fi
    log "eval $setn/$arm <- $path"
    "$PY" -I scripts/analysis/eval_holdout_position_kl.py \
        --data "$roll" --selected "$sel" \
        --models "base=$BASE_MODEL" "$arm=$path" \
        --teacher-path "$TEACHER_PATH" \
        --base-name base --device "$DEVICE" --threads "$THREADS" \
        --out "$out" > "$TASK/logs/eval_${setn}_${arm}.log" 2>&1 \
      || { log "eval $setn/$arm FAILED"; touch "$TASK/FAIL_EVAL_${setn}_${arm}"; }
  done
done

# ---------- stage 3: analysis -------------------------------------------------
"$PY" -I "$TASK/analyze_newq_heldout.py" --task-dir "$TASK" \
    > "$TASK/logs/analyze.log" 2>&1 \
  && log "stage3: analysis written" || log "stage3: analysis FAILED (npz kept, rerun anytime)"

touch "$TASK/EVAL_DONE"
ls "$TASK"/eval/*.summary.json >/dev/null 2>&1 && touch "$TASK/QUEUE_DONE"
log "all stages finished"
