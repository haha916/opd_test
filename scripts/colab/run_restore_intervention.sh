#!/bin/bash
# Restore / withdraw probability-mass interventions at R(s) states.
#
# Two trajectory sources:
#   teacher : the teacher-prefix rollouts from teacher_prefix_20261124
#   train   : the original fixedfkl / fixedrkl natural rollouts from
#             exploration_20261122 (100 questions x 4 samples each), or
#             TRAIN_ROLLOUTS=<file|dir> (all rows), or a generated fallback
#
# At every selected prefix we take the full-vocabulary next-token
# distributions of teacher / base / FKL / RKL and define
#   R(s) = {v : p_T(v) > tau_T, p_base(v) < tau_s,
#                p_FKL(v) >= tau_s, p_RKL(v) < tau_s}
# (tokens FKL recovers and RKL does not).  The intervention conditions are:
#
#   role=fkl : original, withdraw_R (R mass -> RKL level), sham
#   role=rkl : original, inject_R   (R mass -> FKL level), sham
#
# The sham applies the same *relative* mass change to a matched non-target
# token set, so the real effect can be compared with a same-size perturbation
# elsewhere in the distribution.  EOS mass is held fixed.
#
# No trajectory pre-filtering:
#   teacher states use the existing candidate table, which covers all 400
#   teacher trajectories, stratified by G1-G4 with --drop-empty-R;
#   train states walk the runtime rollout file in order and keep the first
#   eligible prefixes per question until the caps are filled.
#
# Stages:
#   train_rollouts          reuse TRAIN_ROLLOUTS or the original arm rollouts;
#                           generate fixed-pool rollouts only as a fallback
#   states_teacher          teacher prefixes -> states + distributions
#   states_train            training prefixes -> states + distributions
#   interventions_teacher_fkl / _rkl
#   interventions_train_fkl / _rkl
#   analyze                 five-condition tables for both sources + combined md
#   forced_teacher_fkl/_rkl optional scaled forced/natural replication
#   analyze_forced          P0/P1 analysis of the scaled forced/natural run
#   validate                CPU acceptance check of R/P surgery
#
# Default run (new table + scaled forced/natural):
#   STAGES="train_rollouts states_teacher states_train \
#           interventions_teacher_fkl interventions_teacher_rkl \
#           interventions_train_fkl interventions_train_rkl analyze \
#           forced_teacher_fkl forced_teacher_rkl analyze_forced"
# Split it across Colab cells; states are reused and generations resume.
# Set FORCE_STATES=1 to rebuild states after changing scale knobs.
#
# Pilot:
#   PILOT=1 STAGES="..." bash run_restore_intervention.sh
#
# One stage per Colab cell; every generation stage resumes.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY=${PYTHON:-${VENV_DIR:-/content/verl_env}/bin/python}

OUTPUT_ROOT=${OUTPUT_ROOT:-/content/drive/MyDrive/outputs}
TEACHER_ROOT=${TEACHER_ROOT:-$OUTPUT_ROOT/teacher_prefix_20261124}
OUT_ROOT=${OUT_ROOT:-$OUTPUT_ROOT/restore_intervention_20261126}

BASE_MODEL=${BASE_MODEL:-/content/models/Qwen3-1.7B}
TEACHER_MODEL=${TEACHER_MODEL:-/content/models/Qwen3-4B-Instruct-2507}
TOKENIZER_PATH=${TOKENIZER_PATH:-$BASE_MODEL}
DATA_PROCESSED=${DATA_PROCESSED:-/content/data/grpo_processed}
FKL_CKPT=${FKL_CKPT:-$OUTPUT_ROOT/fixedfkl60/train/step_0060}
RKL_CKPT=${RKL_CKPT:-$OUTPUT_ROOT/fixedrkl60/train/step_0060}

TEACHER_ROLLOUTS=${TEACHER_ROLLOUTS:-$TEACHER_ROOT/rollouts/teacher}
TEACHER_CAND=${TEACHER_CAND:-$TEACHER_ROOT/candidates}
FAMILIARITY=${FAMILIARITY:-$TEACHER_ROOT/familiarity.jsonl}

# Training-time trajectories.  Priority:
#   1) TRAIN_ROLLOUTS=<file|dir>: one trajectory set, all rows, no selected_64;
#   2) the fixedfkl / fixedrkl natural rollouts from the original
#      exploration_20261122 study (100 questions x 4 samples each);
#   3) otherwise generate fixed-pool rollouts on Colab.
TRAIN_ROLLOUTS=${TRAIN_ROLLOUTS:-}
TRAIN_ROLLOUTS_FKL=${TRAIN_ROLLOUTS_FKL:-$OUTPUT_ROOT/exploration_20261122/rollouts/fixedfkl}
TRAIN_ROLLOUTS_RKL=${TRAIN_ROLLOUTS_RKL:-$OUTPUT_ROOT/exploration_20261122/rollouts/fixedrkl}
TRAIN_MODEL=${TRAIN_MODEL:-$BASE_MODEL}
TRAIN_N_SAMPLES=${TRAIN_N_SAMPLES:-8}
TRAIN_N_QUERIES=${TRAIN_N_QUERIES:-16}
TRAIN_PROMPTS=${TRAIN_PROMPTS:-$REPO/outputs/teacher_state_traj_20261109/prompts.pkl}
TRAIN_QUERIES=${TRAIN_QUERIES:-$REPO/outputs/diverse_queries_20261109.json}
TRAIN_PARQUET=${TRAIN_PARQUET:-$DATA_PROCESSED/train_opd_5120.parquet}

STAGES=${STAGES:-"train_rollouts states_teacher states_train interventions_teacher_fkl interventions_teacher_rkl interventions_train_fkl interventions_train_rkl analyze forced_teacher_fkl forced_teacher_rkl analyze_forced"}

SAMPLES=${SAMPLES:-16}
# teacher states come from the existing candidate table, scaled per group.
# The global cap defaults to 4 x per-group so no group is truncated.
TEACHER_PER_GROUP=${TEACHER_PER_GROUP:-60}
TEACHER_MAX_STATES=${TEACHER_MAX_STATES:-$((4 * TEACHER_PER_GROUP))}
TEACHER_MAX_PER_Q=${TEACHER_MAX_PER_Q:-2}
# training states come from the arm-natural or runtime rollout file, fixed
# fractions.  TRAIN_MAX_PER_Q=0 picks 1 per arm for the 100-question arm
# rollouts (200 states) and 8 for the 16-question generated fallback (128).
TRAIN_STATES=${TRAIN_STATES:-200}
TRAIN_MAX_PER_Q=${TRAIN_MAX_PER_Q:-0}
POSITION_FRACS_TRAIN=${POSITION_FRACS_TRAIN:-"0.2 0.4 0.6 0.8"}
MAX_NEW=${MAX_NEW:-16384}
MAX_LEN=${MAX_LEN:-34000}
MAX_PROMPT_TEACHER=${MAX_PROMPT_TEACHER:-16000}
MAX_PROMPT_TRAIN=${MAX_PROMPT_TRAIN:-12000}
CHUNK=${CHUNK:-4}
GPU_UTIL=${GPU_UTIL:-0.85}
MAX_SEQS=${MAX_SEQS:-32}
FORCE_STATES=${FORCE_STATES:-0}

# Scaled forced/natural stage (teacher candidates, 100/group x 16).
PER_GROUP=${PER_GROUP:-100}
MAX_PER_TRAJ=${MAX_PER_TRAJ:-4}
NAT_OVERSAMPLE=${NAT_OVERSAMPLE:-2}

if [ "${PILOT:-0}" = "1" ]; then
  SAMPLES=8
  TEACHER_PER_GROUP=10
  TEACHER_MAX_STATES=60
  TRAIN_STATES=32
  PER_GROUP=20
fi

STATE_T="$OUT_ROOT/states_teacher"
STATE_R="$OUT_ROOT/states_train"
IV_DIR="$OUT_ROOT/interventions"
ANA_DIR="$OUT_ROOT/analysis"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$OUT_ROOT" "$IV_DIR" "$ANA_DIR" "$LOG_DIR"

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[ -x "$PY" ] || die "python not found: $PY"
[ -f "$FKL_CKPT/config.json" ] || die "missing FKL checkpoint: $FKL_CKPT"
[ -f "$RKL_CKPT/config.json" ] || die "missing RKL checkpoint: $RKL_CKPT"
if [ ! -e "$TEACHER_ROLLOUTS" ]; then
  say "WARN: missing teacher rollouts: $TEACHER_ROLLOUTS (teacher stages will fail)"
fi

run_logged() {
  local name=$1; shift
  local log="$LOG_DIR/${name}_$(date +%m%d_%H%M%S).log"
  say ""
  say ">>> [$name] $*"
  set -o pipefail
  "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  say ">>> [$name] rc=$rc log=$log"
  return $rc
}

stage_train_rollouts() {
  if [ -n "$TRAIN_ROLLOUTS" ] && { [ -f "$TRAIN_ROLLOUTS" ] || [ -d "$TRAIN_ROLLOUTS" ]; }; then
    say "[train_rollouts] reuse TRAIN_ROLLOUTS=$TRAIN_ROLLOUTS"
    return 0
  fi
  if [ -d "$TRAIN_ROLLOUTS_FKL" ] && [ -d "$TRAIN_ROLLOUTS_RKL" ]; then
    say "[train_rollouts] reuse original arm rollouts:"
    say "  fkl=$TRAIN_ROLLOUTS_FKL"
    say "  rkl=$TRAIN_ROLLOUTS_RKL"
    return 0
  fi
  TRAIN_ROLLOUTS="$OUT_ROOT/train_rollouts/train.jsonl"
  mkdir -p "$OUT_ROOT/train_rollouts"
  [ -f "$TRAIN_PROMPTS" ] || die "missing --prompts file: $TRAIN_PROMPTS"
  [ -f "$TRAIN_QUERIES" ] || die "missing --queries file: $TRAIN_QUERIES"
  run_logged train_rollouts "$PY" -I \
    "$REPO/scripts/analysis/gen_fixed_pool_rollouts_for_model.py" \
    --model-path "$TRAIN_MODEL" --out "$TRAIN_ROLLOUTS" \
    --prompts "$TRAIN_PROMPTS" --queries "$TRAIN_QUERIES" \
    --parquet "$TRAIN_PARQUET" \
    --n-queries "$TRAIN_N_QUERIES" --n-samples "$TRAIN_N_SAMPLES" \
    --max-tokens 7168 --gpu-mem-util "$GPU_UTIL" --seed 20261126
}

stage_states_teacher() {
  # Candidate-based selection over ALL teacher trajectories (no trajectory
  # pre-filter); --drop-empty-R removes no-op states.
  if [ "$FORCE_STATES" != "1" ] && [ -f "$STATE_T/states.jsonl" ] && \
     [ -f "$STATE_T/distributions.npz" ]; then
    say "[states_teacher] reuse $STATE_T"
    return 0
  fi
  [ -e "$TEACHER_ROLLOUTS" ] || die "missing teacher rollouts: $TEACHER_ROLLOUTS"
  [ -f "$TEACHER_CAND/candidates_base.jsonl" ] || \
    die "missing teacher candidates: $TEACHER_CAND/candidates_base.jsonl"
  run_logged states_teacher "$PY" -I \
    "$REPO/scripts/analysis/build_state_panel.py" \
    --candidates "$TEACHER_CAND/candidates_base.jsonl" \
    --arm-logp "fkl=$TEACHER_CAND/arm_top1_fixedfkl.npz" \
               "rkl=$TEACHER_CAND/arm_top1_fixedrkl.npz" \
    --reference "$TEACHER_ROLLOUTS" \
    --teacher-path "$TEACHER_MODEL" --base-model "$BASE_MODEL" \
    --models "fkl=$FKL_CKPT" "rkl=$RKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --groups G1 G2 G3 G4 --per-group "$TEACHER_PER_GROUP" \
    --max-states "$TEACHER_MAX_STATES" \
    --max-per-question "$TEACHER_MAX_PER_Q" --question-cap-scope group \
    --drop-empty-R --span-tokens 1 --max-prompt "$MAX_PROMPT_TEACHER" \
    --out-dir "$STATE_T" --device cuda
}

stage_states_train() {
  if [ "$FORCE_STATES" != "1" ] && [ -f "$STATE_R/states.jsonl" ] && \
     [ -f "$STATE_R/distributions.npz" ]; then
    say "[states_train] reuse $STATE_R"
    return 0
  fi
  local max_per_q=$TRAIN_MAX_PER_Q per_q_scope=global
  local -a rollout_args bench_args
  if [ -n "$TRAIN_ROLLOUTS" ] && [ -e "$TRAIN_ROLLOUTS" ]; then
    # One trajectory set (e.g. dumped training-pool rollouts), all rows.
    rollout_args=("train=$TRAIN_ROLLOUTS")
    bench_args=(--benchmarks train --bench-name train --question-key query
                --questions-per-bench 0)
    [ "$max_per_q" = "0" ] && max_per_q=8
  elif [ -d "$TRAIN_ROLLOUTS_FKL" ] && [ -d "$TRAIN_ROLLOUTS_RKL" ]; then
    # Original arm-natural rollouts: 100 questions x 4 samples each.
    # One state per arm per question -> 100 questions x 2 arms = 200 states.
    rollout_args=("fkl=$TRAIN_ROLLOUTS_FKL" "rkl=$TRAIN_ROLLOUTS_RKL")
    bench_args=(--benchmarks aime24 aime25 amc23 --questions-per-bench 0 0 0)
    per_q_scope=tag
    [ "$max_per_q" = "0" ] && max_per_q=1
  else
    die "no training trajectories: set TRAIN_ROLLOUTS, set TRAIN_ROLLOUTS_FKL/RKL, or run STAGES=train_rollouts"
  fi
  say "[states_train] rollouts=${rollout_args[*]} max_per_q=$max_per_q scope=$per_q_scope"
  run_logged states_train "$PY" -I \
    "$REPO/scripts/analysis/collect_recovery_states.py" \
    --rollouts "${rollout_args[@]}" \
    --teacher-path "$TEACHER_MODEL" --base-model "$BASE_MODEL" \
    --fkl-model "$FKL_CKPT" --rkl-model "$RKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" \
    "${bench_args[@]}" \
    --position-fracs $POSITION_FRACS_TRAIN \
    --per-question-scope "$per_q_scope" \
    --max-per-question "$max_per_q" --max-states "$TRAIN_STATES" \
    --stop-when-full --save-distributions \
    --max-prompt-len "$MAX_PROMPT_TRAIN" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --device cuda --out-dir "$STATE_R"
}

stage_interventions_teacher_fkl() {
  [ -e "$TEACHER_ROLLOUTS" ] || die "missing teacher rollouts: $TEACHER_ROLLOUTS"
  run_logged interventions_teacher_fkl "$PY" -I \
    "$REPO/scripts/analysis/run_panel_branches.py" --mode intervention \
    --states "$STATE_T/states.jsonl" --reference "$TEACHER_ROLLOUTS" \
    --model-path "$FKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" --tag fixedfkl --model-role fkl \
    --conditions original withdraw_R sham --samples "$SAMPLES" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --chunk "$CHUNK" --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_SEQS" --seed 0 \
    --out-dir "$IV_DIR/teacher_fkl"
}

stage_interventions_teacher_rkl() {
  [ -e "$TEACHER_ROLLOUTS" ] || die "missing teacher rollouts: $TEACHER_ROLLOUTS"
  run_logged interventions_teacher_rkl "$PY" -I \
    "$REPO/scripts/analysis/run_panel_branches.py" --mode intervention \
    --states "$STATE_T/states.jsonl" --reference "$TEACHER_ROLLOUTS" \
    --model-path "$RKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" --tag fixedrkl --model-role rkl \
    --conditions original inject_R sham --samples "$SAMPLES" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --chunk "$CHUNK" --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_SEQS" --seed 0 \
    --out-dir "$IV_DIR/teacher_rkl"
}

stage_interventions_train_fkl() {
  run_logged interventions_train_fkl "$PY" -I \
    "$REPO/scripts/analysis/run_panel_branches.py" --mode intervention \
    --states "$STATE_R/states.jsonl" --model-path "$FKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" --tag fixedfkl --model-role fkl \
    --conditions original withdraw_R sham --samples "$SAMPLES" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --chunk "$CHUNK" --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_SEQS" --seed 0 \
    --out-dir "$IV_DIR/train_fkl"
}

stage_interventions_train_rkl() {
  run_logged interventions_train_rkl "$PY" -I \
    "$REPO/scripts/analysis/run_panel_branches.py" --mode intervention \
    --states "$STATE_R/states.jsonl" --model-path "$RKL_CKPT" \
    --tokenizer-path "$TOKENIZER_PATH" --tag fixedrkl --model-role rkl \
    --conditions original inject_R sham --samples "$SAMPLES" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --chunk "$CHUNK" --gpu-memory-utilization "$GPU_UTIL" \
    --max-num-seqs "$MAX_SEQS" --seed 0 \
    --out-dir "$IV_DIR/train_rkl"
}

stage_validate() {
  run_logged validate_teacher "$PY" -I \
    "$REPO/scripts/analysis/validate_interventions.py" \
    --states "$STATE_T/states.jsonl" \
    --distributions "$STATE_T/distributions.npz" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --out-dir "$OUT_ROOT/intervention_check_teacher"
  run_logged validate_train "$PY" -I \
    "$REPO/scripts/analysis/validate_interventions.py" \
    --states "$STATE_R/states.jsonl" \
    --distributions "$STATE_R/distributions.npz" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --out-dir "$OUT_ROOT/intervention_check_train"
}

stage_analyze() {
  run_logged analyze_teacher "$PY" -I \
    "$REPO/scripts/analysis/analyze_panel.py" \
    --states "$STATE_T/states.jsonl" \
    --intervention \
      "fkl=$IV_DIR/teacher_fkl/intervention_fixedfkl.jsonl" \
      "rkl=$IV_DIR/teacher_rkl/intervention_fixedrkl.jsonl" \
    --out-dir "$ANA_DIR/teacher"
  run_logged analyze_train "$PY" -I \
    "$REPO/scripts/analysis/analyze_panel.py" \
    --states "$STATE_R/states.jsonl" \
    --intervention \
      "fkl=$IV_DIR/train_fkl/intervention_fixedfkl.jsonl" \
      "rkl=$IV_DIR/train_rkl/intervention_fixedrkl.jsonl" \
    --out-dir "$ANA_DIR/train"
  {
    echo "# Restore intervention: teacher-prefix trajectories"
    echo
    cat "$ANA_DIR/teacher/PANEL.md"
    echo
    echo "# Restore intervention: training-time trajectories"
    echo
    cat "$ANA_DIR/train/PANEL.md"
  } > "$OUT_ROOT/RESTORE_INTERVENTION.md"
  say "combined table -> $OUT_ROOT/RESTORE_INTERVENTION.md"
}

stage_forced_teacher_fkl() {
  run_logged forced_teacher_fkl "$PY" -I \
    "$REPO/scripts/analysis/run_counterfactual_branches.py" \
    --candidates "$TEACHER_CAND/candidates_base.jsonl" \
    --reference "$TEACHER_ROLLOUTS" \
    --arm-logp "fixedfkl=$TEACHER_CAND/arm_top1_fixedfkl.npz" \
               "fixedrkl=$TEACHER_CAND/arm_top1_fixedrkl.npz" \
    --pair fixed --model-path "$FKL_CKPT" --tag fixedfkl \
    --out-dir "$OUT_ROOT/forced_teacher/fkl" \
    --groups G1 G2 G3 G4 --per-group "$PER_GROUP" \
    --samples "$SAMPLES" --natural-oversample "$NAT_OVERSAMPLE" \
    --max-per-traj "$MAX_PER_TRAJ" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS"
}

stage_forced_teacher_rkl() {
  run_logged forced_teacher_rkl "$PY" -I \
    "$REPO/scripts/analysis/run_counterfactual_branches.py" \
    --candidates "$TEACHER_CAND/candidates_base.jsonl" \
    --reference "$TEACHER_ROLLOUTS" \
    --arm-logp "fixedfkl=$TEACHER_CAND/arm_top1_fixedfkl.npz" \
               "fixedrkl=$TEACHER_CAND/arm_top1_fixedrkl.npz" \
    --pair fixed --model-path "$RKL_CKPT" --tag fixedrkl \
    --out-dir "$OUT_ROOT/forced_teacher/rkl" \
    --groups G1 G2 G3 G4 --per-group "$PER_GROUP" \
    --samples "$SAMPLES" --natural-oversample "$NAT_OVERSAMPLE" \
    --max-per-traj "$MAX_PER_TRAJ" \
    --max-new-tokens "$MAX_NEW" --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS"
}

stage_analyze_forced() {
  [ -f "$FAMILIARITY" ] || die "missing familiarity file: $FAMILIARITY"
  run_logged analyze_forced "$PY" -I \
    "$REPO/scripts/analysis/analyze_teacher_prefix_cf.py" \
    --selection-fkl "$OUT_ROOT/forced_teacher/fkl/selection.jsonl" \
    --branches-fkl "$OUT_ROOT/forced_teacher/fkl/branches_fixedfkl.jsonl" \
    --selection-rkl "$OUT_ROOT/forced_teacher/rkl/selection.jsonl" \
    --branches-rkl "$OUT_ROOT/forced_teacher/rkl/branches_fixedrkl.jsonl" \
    --familiarity "$FAMILIARITY" --samples "$SAMPLES" \
    --out-dir "$OUT_ROOT/analysis_forced_teacher"
}

say "============================================================"
say " restore / withdraw intervention at R(s)"
say " out=$OUT_ROOT"
say " stages=$STAGES"
say " samples=$SAMPLES teacher_per_group=$TEACHER_PER_GROUP train_states=$TRAIN_STATES"
say " forced: per_group=$PER_GROUP"
say "============================================================"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || true

for stage in $STAGES; do
  case "$stage" in
    train_rollouts) stage_train_rollouts || exit 1 ;;
    states_teacher) stage_states_teacher || exit 1 ;;
    states_train) stage_states_train || exit 1 ;;
    interventions_teacher_fkl) stage_interventions_teacher_fkl || exit 1 ;;
    interventions_teacher_rkl) stage_interventions_teacher_rkl || exit 1 ;;
    interventions_train_fkl) stage_interventions_train_fkl || exit 1 ;;
    interventions_train_rkl) stage_interventions_train_rkl || exit 1 ;;
    analyze) stage_analyze || exit 1 ;;
    forced_teacher_fkl) stage_forced_teacher_fkl || exit 1 ;;
    forced_teacher_rkl) stage_forced_teacher_rkl || exit 1 ;;
    analyze_forced) stage_analyze_forced || exit 1 ;;
    validate) stage_validate || exit 1 ;;
    *) die "unknown stage: $stage" ;;
  esac
done

say ""
say "done."
say "  states teacher : $STATE_T"
say "  states train   : $STATE_R"
say "  interventions  : $IV_DIR"
say "  tables         : $OUT_ROOT/RESTORE_INTERVENTION.md"
say "  logs           : $LOG_DIR"
