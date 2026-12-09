#!/bin/bash
# Fixed-trajectory training on Colab: benchmark-score curve every 10 steps.
#
# Two arms (RKL / FKL) train on the fixed 64-trajectory pool
# (multiquery_fixed_20261109, --all-positions) for 100 steps with the
# standard fixed-pool hyperparameters (lr 3e-6, batch 64, seed 0, same
# student/teacher/base data as tasks/zeroconf_20261206).  Snapshots at
# steps 10..100; every checkpoint (plus the base model) is evaluated on
# aime24/25/amc23 with the project's fixed eval protocol (n=4, 32k
# tokens, temperature 1.0 / top_p 1.0 / top_k -1, non-thinking).
#
# Everything lives on the Colab VM disk (/content) and is printed to
# stdout: each finished checkpoint prints one score line and each arm
# prints the cumulative curve table, so the notebook itself shows the
# result as it runs.  Nothing is written to Drive.  When GITHUB_TOKEN
# is set (token cell), the small artifacts are also pushed back to
# opd_test (colab_results/fixedtraj_curve_20261206/) after the base
# eval and after each arm -- so finished arms survive a runtime reset.
#
# Resumable within the same VM: finished evals are skipped
# (all_summary.json), a finished arm is skipped (step_0100).  A training
# interrupted mid-run restarts that arm from step 1.  If the runtime is
# deleted, everything reruns from scratch.
#
# Usage:
#   bash scripts/colab/run_fixedtraj_curve_20261206.sh
#   ARMS="fkl" bash scripts/colab/run_fixedtraj_curve_20261206.sh   # one arm
#   KEEP_CKPTS=1 bash scripts/colab/run_fixedtraj_curve_20261206.sh # no cleanup
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON=${PYTHON:-/content/verl_env/bin/python}
[ -x "$PYTHON" ] || { echo "ERROR: $PYTHON not found (run the env cell first)"; exit 1; }
export PATH="$(dirname "$PYTHON"):$PATH"
export VIRTUAL_ENV="$(dirname "$(dirname "$PYTHON")")"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

MODEL_PATH=${MODEL_PATH:-/content/models/Qwen3-1.7B}
TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-/content/models/Qwen3-4B-Instruct-2507}
DATA_DIR=${DATA_DIR:-/content/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/content/outputs}

STAMP=20261206
TASK=fixedtraj_curve_${STAMP}
LOCAL_ROOT="${OUTPUT_ROOT}/${TASK}"
EVAL_ROOT="${LOCAL_ROOT}/eval"
LOG_DIR="${LOCAL_ROOT}/logs"
mkdir -p "$EVAL_ROOT" "$LOG_DIR"
LOG_FILE="${LOG_DIR}/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# Fixed-pool training data (committed under colab_data/)
DATA="${REPO_ROOT}/colab_data/multiquery_fixed_20261109/teacher_logp.jsonl"
SELECTED="${REPO_ROOT}/colab_data/multiquery_fixed_20261109/selected_64.json"
TRAIN="${REPO_ROOT}/scripts/analysis/train_fixed_pool_position_mask_loss.py"
EVAL="${REPO_ROOT}/scripts/eval/eval_ckpt_bench.py"
COLLECT="${REPO_ROOT}/scripts/eval/collect_eval_curve.py"
PROCESSED="${DATA_DIR}/grpo_processed"

# Training: identical to the fixed-pool line (zeroconf/mass_select/fkl60),
# only steps=100 and periodic snapshots differ.
STEPS=${STEPS:-100}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
SAVE_STEPS=${SAVE_STEPS:-"10,20,30,40,50,60,70,80,90"}
ARMS=${ARMS:-"rkl fkl"}
KEEP_CKPTS=${KEEP_CKPTS:-0}

# Eval: project fixed protocol (T1.0/p1.0/k-1), same as taopd/tide/tip_T1p1
# and the 11-19 fkl60 fixed-trajectory eval.
BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc23"}
EVAL_N=${EVAL_N:-4}
EVAL_MAX_TOKENS=${EVAL_MAX_TOKENS:-32768}
EVAL_MAX_MODEL_LEN=${EVAL_MAX_MODEL_LEN:-34000}
EVAL_TEMPERATURE=${EVAL_TEMPERATURE:-1.0}
EVAL_TOP_P=${EVAL_TOP_P:-1.0}
EVAL_TOP_K=${EVAL_TOP_K:--1}
EVAL_GPU_MEM_UTIL=${EVAL_GPU_MEM_UTIL:-0.85}
EVAL_MAX_NUM_SEQS=${EVAL_MAX_NUM_SEQS:-12}

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)
echo "=== fixed-trajectory 100-step score curve ==="
date
echo "repo     : $REPO_ROOT"
echo "gpu      : $(nvidia-smi -L 2>/dev/null | head -1) (${VRAM_MIB:-?} MiB)"
echo "data     : $DATA"
echo "arms     : $ARMS | steps=$STEPS lr=$LR bs=$BS seed=$SEED"
echo "eval     : $BENCHMARKS | n=$EVAL_N | T=$EVAL_TEMPERATURE p=$EVAL_TOP_P k=$EVAL_TOP_K"
echo "out      : $EVAL_ROOT (VM disk, printed here -- no Drive)"
echo "============================================="

# --- preflight -------------------------------------------------------------
missing=0
for f in "$PYTHON" "$MODEL_PATH/config.json" "$TEACHER_MODEL_PATH/config.json" \
         "$DATA" "$SELECTED" "$TRAIN" "$EVAL" "$COLLECT"; do
    [ -e "$f" ] || { echo "MISS $f"; missing=1; }
done
for b in $BENCHMARKS; do
    [ -f "${PROCESSED}/val_${b}.parquet" ] || missing=1
done
if [ "$missing" -ne 0 ]; then
    echo ">>> preparing benchmark parquets"
    "$PYTHON" "${REPO_ROOT}/src/data/prepare_grpo_data.py" \
        --data-dir "$DATA_DIR" \
        --output-dir "$PROCESSED" \
        --train-ratio 1.0 \
        --benchmarks math500 aime24 aime25 amc23 || exit 2
fi
for b in $BENCHMARKS; do
    [ -f "${PROCESSED}/val_${b}.parquet" ] || { echo "MISS val_${b}.parquet"; exit 2; }
done
AVAIL_GB=$(df -BG /content | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "[disk] /content free: ${AVAIL_GB}G (need ~45G per arm with snapshots)"
if [ "$AVAIL_GB" -lt 45 ]; then
    echo "ERROR: not enough disk for checkpoints; free space or set SAVE_STEPS=''"
    exit 3
fi

# Print one score line for a finished checkpoint (notebook-visible progress).
show_point() {  # $1 = arm, $2 = all_summary.json path
    "$PYTHON" - "$1" "$2" <<'PY'
import json, sys

arm, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
per = d.get("per_bench", {})

def g(b):
    v = per.get(b, {}).get("acc_mean")
    return f"{v:.4f}" if isinstance(v, (int, float)) else "  nan"

macro = d.get("macro_acc_mean")
macro = f"{macro:.4f}" if isinstance(macro, (int, float)) else "  nan"
print(f"[curve] {arm:>3} {d.get('tag', '?'):>9}  macro={macro}  "
      f"aime24={g('aime24')} aime25={g('aime25')} amc23={g('amc23')}  "
      f"pass={d.get('macro_pass_n')}", flush=True)
PY
}

# --- shared base eval (step_000) --------------------------------------------
BASE_TAG_DIR="${EVAL_ROOT}/base/step_000"
base_eval() {
    if [ -f "${BASE_TAG_DIR}/all_summary.json" ]; then
        echo "[skip] base step_000 (already evaluated)"
        return 0
    fi
    echo "[eval] base step_000: $MODEL_PATH"
    "$PYTHON" -I "$EVAL" \
        --model-path "$MODEL_PATH" \
        --tokenizer-path "$MODEL_PATH" \
        --tag step_000 \
        --benchmarks $BENCHMARKS \
        --data-dir "$PROCESSED" \
        --out-dir "$BASE_TAG_DIR" \
        --n "$EVAL_N" \
        --max-tokens "$EVAL_MAX_TOKENS" \
        --temperature "$EVAL_TEMPERATURE" \
        --top-p "$EVAL_TOP_P" \
        --top-k "$EVAL_TOP_K" \
        --max-model-len "$EVAL_MAX_MODEL_LEN" \
        --max-num-seqs "$EVAL_MAX_NUM_SEQS" \
        --gpu-memory-utilization "$EVAL_GPU_MEM_UTIL" \
        --no-enable-thinking \
        > "${LOG_DIR}/base_step000_eval.log" 2>&1
}
base_eval || { echo "ERROR: base eval failed"; exit 4; }
[ -f "${BASE_TAG_DIR}/all_summary.json" ] && show_point base "${BASE_TAG_DIR}/all_summary.json"
bash "${REPO_ROOT}/scripts/colab/push_fixedtraj_results.sh"

# --- per arm: train -> eval -> collect --------------------------------------
for arm in $ARMS; do
    ARM_EVAL="${EVAL_ROOT}/${arm}"
    mkdir -p "$ARM_EVAL"
    # base summary is shared; give each arm a copy for curve collection
    if [ ! -f "${ARM_EVAL}/step_000/all_summary.json" ] \
       && [ -f "${BASE_TAG_DIR}/all_summary.json" ]; then
        cp -r "$BASE_TAG_DIR" "${ARM_EVAL}/step_000"
    fi

    out="${LOCAL_ROOT}/${arm}arm/train"
    if [ -f "${out}/step_0100/model.safetensors" ]; then
        echo "[skip] train $arm (step_0100 exists)"
    else
        echo
        echo ">>> TRAIN arm=$arm (steps=$STEPS lr=$LR bs=$BS seed=$SEED)"
        "$PYTHON" -I "$TRAIN" \
            --data "$DATA" --selected "$SELECTED" \
            --all-positions --loss "$arm" \
            --model-path "$MODEL_PATH" --teacher-path "$TEACHER_MODEL_PATH" \
            --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
            --save-steps "$SAVE_STEPS" \
            --out-dir "$out" \
            > "${LOG_DIR}/${arm}_train.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ] || [ ! -f "${out}/step_0100/model.safetensors" ]; then
            echo "ERROR: train $arm failed rc=$rc; tail of log:"
            tail -40 "${LOG_DIR}/${arm}_train.log"
            exit 5
        fi
    fi
    cp "${out}/metrics.jsonl" "${ARM_EVAL}/metrics.jsonl" 2>/dev/null || true
    cp "${out}/config.json" "${ARM_EVAL}/train_config.json" 2>/dev/null || true

    echo
    echo ">>> EVAL arm=$arm (base + steps 10..${STEPS})"
    for step_dir in "$out"/step_*; do
        [ -f "${step_dir}/config.json" ] || continue
        step=$(basename "$step_dir")           # step_0010
        num=$((10#${step#step_}))
        tag=$(printf 'step_%03d' "$num")
        tag_dir="${ARM_EVAL}/${tag}"
        if [ -f "${tag_dir}/all_summary.json" ]; then
            echo "[skip] $arm $tag (already evaluated)"
            continue
        fi
        echo "[eval] $arm $tag: $step_dir"
        "$PYTHON" -I "$EVAL" \
            --model-path "$step_dir" \
            --tokenizer-path "$MODEL_PATH" \
            --tag "$tag" \
            --benchmarks $BENCHMARKS \
            --data-dir "$PROCESSED" \
            --out-dir "$tag_dir" \
            --n "$EVAL_N" \
            --max-tokens "$EVAL_MAX_TOKENS" \
            --temperature "$EVAL_TEMPERATURE" \
            --top-p "$EVAL_TOP_P" \
            --top-k "$EVAL_TOP_K" \
            --max-model-len "$EVAL_MAX_MODEL_LEN" \
            --max-num-seqs "$EVAL_MAX_NUM_SEQS" \
            --gpu-memory-utilization "$EVAL_GPU_MEM_UTIL" \
            --no-enable-thinking \
            > "${LOG_DIR}/${arm}_${tag}_eval.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ] || [ ! -f "${tag_dir}/all_summary.json" ]; then
            echo "ERROR: eval $arm $tag failed rc=$rc; tail of log:"
            tail -40 "${LOG_DIR}/${arm}_${tag}_eval.log"
            exit 6
        fi
        show_point "$arm" "${tag_dir}/all_summary.json"
    done

    echo
    echo ">>> CURVE arm=$arm (all evaluated points)"
    "$PYTHON" -I "$COLLECT" --root "$ARM_EVAL" --benchmarks $BENCHMARKS \
        | tee "${LOG_DIR}/${arm}_curve.log"

    # persist partial results to git as soon as an arm is done
    bash "${REPO_ROOT}/scripts/colab/push_fixedtraj_results.sh"

    if [ "$KEEP_CKPTS" != "1" ]; then
        echo "[cleanup] deleting $out snapshots (scores already shown above)"
        rm -rf "$LOCAL_ROOT/${arm}arm"
    fi
done

echo
echo "=== FINAL CURVES (also at ${EVAL_ROOT}/<arm>/curve.csv) ==="
for arm in $ARMS; do
    echo "--- $arm ---"
    cat "${EVAL_ROOT}/${arm}/curve.csv" 2>/dev/null || echo "(no curve)"
done
echo
echo "=== finished ==="
date
echo "eval dir : $EVAL_ROOT"
echo "results  : colab_results/fixedtraj_curve_${STAMP}/ on github.com/haha916/opd_test (main)"
if [ -z "${GITHUB_TOKEN:-}" ]; then
    echo "NOTE     : GITHUB_TOKEN was not set -- results are NOT on git yet;"
    echo "           run the token cell + 'bash scripts/colab/push_fixedtraj_results.sh'"
fi
