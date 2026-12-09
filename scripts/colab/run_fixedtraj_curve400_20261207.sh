#!/bin/bash
# Fixed-trajectory training on Colab: 400-step RKL arm, benchmark-score
# + generation-length curve every 20 steps after step 100.
#
# Follow-up to fixedtraj_curve_20261206 (100 steps, RKL+FKL): that run
# showed generation length steadily increasing, so this one trains the
# RKL arm for 400 steps on the same fixed 64-trajectory pool
# (multiquery_fixed_20261109, --all-positions, lr 3e-6, batch 64,
# seed 0 -- same student Qwen3-1.7B <- teacher Qwen3-4B-Instruct-2507;
# same seed => steps 1..100 replicate the previous run's trajectory).
#
# No snapshots before step 100 (nothing to eval there), then snapshots
# at 100,120,...,380 plus the final step_400; every checkpoint (plus
# the base model) is evaluated on aime24/25/amc23 with the project's
# fixed eval protocol (n=4, 32k tokens, temperature 1.0 / top_p 1.0 /
# top_k -1, non-thinking).  Each finished point prints one line with
# macro accuracy AND per-bench average response tokens (the length
# signal under observation).
#
# Everything lives on the Colab VM disk (/content) and is printed to
# stdout; nothing is written to Drive.  When GITHUB_TOKEN is set, the
# small artifacts are pushed back to opd_test
# (colab_results/fixedtraj_curve400_20261207/) after the base eval and
# after EVERY evaluated point, so finished points survive a reset.
#
# Disk: 16 snapshots x ~3.4G peak during training (~55G) -- preflight
# enforces enough free space; each snapshot is deleted right after its
# eval succeeds (unless KEEP_CKPTS=1).
#
# Usage:
#   bash scripts/colab/run_fixedtraj_curve400_20261207.sh            # RKL arm
#   ARMS="rkl fkl" bash scripts/colab/run_fixedtraj_curve400_20261207.sh
#   KEEP_CKPTS=1 bash scripts/colab/run_fixedtraj_curve400_20261207.sh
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

STAMP=20261207
TASK=${TASK:-fixedtraj_curve400_${STAMP}}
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
PUSH="${REPO_ROOT}/scripts/colab/push_fixedtraj_results.sh"
PROCESSED="${DATA_DIR}/grpo_processed"

# Training: identical to the fixed-pool line; 400 steps, snapshots only
# from step 100 (eval spec: nothing before step 100, then every 20).
STEPS=${STEPS:-400}
LR=${LR:-3e-6}
BS=${BS:-64}
SEED=${SEED:-0}
SAVE_STEPS=${SAVE_STEPS:-"100,120,140,160,180,200,220,240,260,280,300,320,340,360,380"}
ARMS=${ARMS:-"rkl"}
KEEP_CKPTS=${KEEP_CKPTS:-0}
FINAL_CKPT=$(printf 'step_%04d' "$STEPS")

# Eval: project fixed protocol (T1.0/p1.0/k-1), same as the 20261206 run.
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
echo "=== fixed-trajectory ${STEPS}-step curve (len growth watch) ==="
date
echo "repo     : $REPO_ROOT"
echo "gpu      : $(nvidia-smi -L 2>/dev/null | head -1) (${VRAM_MIB:-?} MiB)"
echo "data     : $DATA"
echo "arms     : $ARMS | steps=$STEPS lr=$LR bs=$BS seed=$SEED"
echo "snapshots: $SAVE_STEPS + $FINAL_CKPT"
echo "eval     : $BENCHMARKS | n=$EVAL_N | T=$EVAL_TEMPERATURE p=$EVAL_TOP_P k=$EVAL_TOP_K"
echo "out      : $EVAL_ROOT (VM disk, printed here -- no Drive)"
echo "============================================="

# --- preflight -------------------------------------------------------------
missing=0
for f in "$PYTHON" "$MODEL_PATH/config.json" "$TEACHER_MODEL_PATH/config.json" \
         "$DATA" "$SELECTED" "$TRAIN" "$EVAL" "$COLLECT" "$PUSH"; do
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
# snapshots coexist during training: count them (save-steps + final) and
# demand the space -- blowing the disk at step 300 would lose the run
N_SNAP=$(( $(echo "$SAVE_STEPS" | awk -F, '{print NF}') + 1 ))
NEED_GB=$(( N_SNAP * 4 + 20 ))
AVAIL_GB=$(df -BG /content | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "[disk] /content free: ${AVAIL_GB}G (snapshots $N_SNAP x ~4G + headroom -> need ${NEED_GB}G)"
if [ "$AVAIL_GB" -lt "$NEED_GB" ]; then
    echo "ERROR: not enough disk for all snapshots; trim SAVE_STEPS or free space"
    exit 3
fi

# Print one score line per finished checkpoint (acc + response length).
show_point() {  # $1 = arm, $2 = all_summary.json path
    "$PYTHON" - "$1" "$2" <<'PY'
import json, sys

arm, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
per = d.get("per_bench", {})

def acc(b):
    v = per.get(b, {}).get("acc_mean")
    return f"{v:.4f}" if isinstance(v, (int, float)) else "  nan"

def ln(b):
    v = per.get(b, {}).get("avg_response_tokens")
    return f"{v:.0f}" if isinstance(v, (int, float)) else " nan"

macro = d.get("macro_acc_mean")
macro = f"{macro:.4f}" if isinstance(macro, (int, float)) else "  nan"
print(f"[curve] {arm:>3} {d.get('tag', '?'):>9}  macro={macro}  "
      f"aime24={acc('aime24')} aime25={acc('aime25')} amc23={acc('amc23')}  "
      f"len24/25/23={ln('aime24')}/{ln('aime25')}/{ln('amc23')}", flush=True)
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
RESULT_DIR="$LOCAL_ROOT" bash "$PUSH"

# --- per arm: train -> eval -> collect --------------------------------------
for arm in $ARMS; do
    ARM_EVAL="${EVAL_ROOT}/${arm}"
    mkdir -p "$ARM_EVAL"
    # base summary is shared; give each arm a copy for curve collection
    if [ ! -f "${ARM_EVAL}/step_000/all_summary.json" ] \
       && [ -f "${BASE_TAG_DIR}/all_summary.json" ]; then
        cp -r "$BASE_TAG_DIR" "${ARM_EVAL}/step_000"
    fi

    # sentinel: snapshots are deleted right after their eval, so the
    # final checkpoint alone cannot prove the arm finished -- .arm_done can
    if [ -f "${ARM_EVAL}/.arm_done" ]; then
        echo "[skip] arm $arm (fully trained + evaluated)"
        continue
    fi

    out="${LOCAL_ROOT}/${arm}arm/train"
    if [ -f "${out}/${FINAL_CKPT}/model.safetensors" ]; then
        echo "[skip] train $arm (${FINAL_CKPT} exists)"
    else
        echo
        echo ">>> TRAIN arm=$arm (steps=$STEPS lr=$LR bs=$BS seed=$SEED)"
        # fresh start: drop any stale snapshots from an interrupted run so
        # they can never be evaluated against the new run's weights
        rm -rf "$LOCAL_ROOT/${arm}arm"
        "$PYTHON" -I "$TRAIN" \
            --data "$DATA" --selected "$SELECTED" \
            --all-positions --loss "$arm" \
            --model-path "$MODEL_PATH" --teacher-path "$TEACHER_MODEL_PATH" \
            --steps "$STEPS" --lr "$LR" --batch-size "$BS" --seed "$SEED" \
            --save-steps "$SAVE_STEPS" \
            --out-dir "$out" \
            > "${LOG_DIR}/${arm}_train.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ] || [ ! -f "${out}/${FINAL_CKPT}/model.safetensors" ]; then
            echo "ERROR: train $arm failed rc=$rc; tail of log:"
            tail -40 "${LOG_DIR}/${arm}_train.log"
            exit 5
        fi
    fi
    cp "${out}/metrics.jsonl" "${ARM_EVAL}/metrics.jsonl" 2>/dev/null || true
    cp "${out}/config.json" "${ARM_EVAL}/train_config.json" 2>/dev/null || true

    echo
    echo ">>> EVAL arm=$arm (base + steps 100..${STEPS} every 20)"
    for step_dir in "$out"/step_*; do
        [ -f "${step_dir}/config.json" ] || continue
        step=$(basename "$step_dir")           # step_0100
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
        RESULT_DIR="$LOCAL_ROOT" bash "$PUSH"
        if [ "$KEEP_CKPTS" != "1" ]; then
            rm -rf "$step_dir"      # snapshot scored -> free the space
        fi
    done

    echo
    echo ">>> CURVE arm=$arm (all evaluated points)"
    "$PYTHON" -I "$COLLECT" --root "$ARM_EVAL" --benchmarks $BENCHMARKS \
        | tee "${LOG_DIR}/${arm}_curve.log"
    touch "${ARM_EVAL}/.arm_done"

    # persist the finished arm's curve to git
    RESULT_DIR="$LOCAL_ROOT" bash "$PUSH"

    if [ "$KEEP_CKPTS" != "1" ]; then
        echo "[cleanup] removing leftovers under $LOCAL_ROOT/${arm}arm"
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
echo "results  : colab_results/${TASK}/ on github.com/haha916/opd_test (main)"
if [ -z "${GITHUB_TOKEN:-}" ]; then
    echo "NOTE     : GITHUB_TOKEN was not set -- results are NOT on git yet;"
    echo "           run the token cell + 'bash scripts/colab/push_fixedtraj_results.sh'"
fi
