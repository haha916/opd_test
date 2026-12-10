#!/bin/bash
# DeepSeek-R1-Distill-Qwen-1.5B student + JustRL teacher (the k500_64-era config).
# Fixed-trajectory k500_64 pool, 30 steps, reverse_kl, token-mean normalization.
# Then 3-bench eval (amc23+aime24+aime25, n=4, 32k), then delete weights
# (keep eval outputs), mirroring the ftsource experiment protocol.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

ROOT=${DSTOK_ROOT:-/nfs100/OPSD_outputs/analysis/dstok_tokenmean_20261205}
RUN_ID=${RUN_ID:-dstok-rkl-30step}
GPU_LIST=${DSTOK_GPUS:-0,1}
export CUDA_VISIBLE_DEVICES="$GPU_LIST"
IFS=',' read -ra _ga <<< "$GPU_LIST"; NUM_GPUS=${#_ga[@]}

export MODEL_PATH=/workspace/models/models/student          # DeepSeek-R1-Distill-Qwen-1.5B
export TEACHER_MODEL_PATH=/workspace/models/models/teacher  # JustRL teacher (1.5B)
export TRAIN_FILE_OVERRIDE=/nfs100/OPSD_outputs/analysis/dapo_state_pool_20261103_114612/selection_k500/selected_64_train.parquet
export OPD_LOSS_TYPE=reverse_kl
export OPD_LOSS_NORMALIZE=token
export OPD_TOKEN_MASK_NORMALIZE=masked
export RUN_ID
export OUTPUT_ROOT="$ROOT/runs"
export TOTAL_TRAINING_STEPS=30
export TOTAL_EPOCHS=30
export SAVE_FREQ=30
export MAX_ACTOR_CKPT_TO_KEEP=1
export TRAIN_BATCH_SIZE=64
export PPO_MINI_BATCH_SIZE=64
export PPO_MICRO_BATCH_SIZE_PER_GPU=1
export LEARNING_RATE=3e-6
export MAX_RESPONSE_LENGTH=8192
export ROLLOUT_N=1
export NUM_GPUS=$NUM_GPUS
export TEST_FREQ=0

mkdir -p "$OUTPUT_ROOT"
echo "=== dstok tokenmean 30step start $(date) GPUs=$GPU_LIST ==="

# NOTE: no OPD_TEACHER_LOGITS_DIR -> worker does live teacher forward
# (JustRL teacher is 1.5B; same pattern as the historical k500_64 runs).
bash scripts/opd/train_opd.sh
st=$?
echo "=== train exit=$st $(date) ==="
[ $st -ne 0 ] && { echo "FATAL: train failed"; exit 1; }

RUN_DIR=$(ls -td "$OUTPUT_ROOT"/*/ 2>/dev/null | head -1)
[ -z "$RUN_DIR" ] && { echo "FATAL: no run dir"; exit 1; }
[ -d "${RUN_DIR}global_step_30" ] || { echo "FATAL: global_step_30 missing in $RUN_DIR"; exit 1; }
echo "=== run dir: $RUN_DIR ==="

python scripts/eval/eval_all_steps.py \
    --run-dir "${RUN_DIR%/}" \
    --steps 30 \
    --benchmarks amc23,aime24,aime25 \
    --num-gpus $NUM_GPUS --gpus "$GPU_LIST" \
    --idle-mem-mib 4096 --idle-util-percent 2 \
    --val-n 4 --max-response-length 32768 \
    --instruction-variant boxed --reward-function math_reward
echo "=== eval exit=$? $(date) ==="

# exit codes of the eval driver are unreliable; verify the actual output rows.
EVAL_JSONL=$(ls "${RUN_DIR}"/eval_all_steps/eval/opd_step30*/0.jsonl 2>/dev/null | head -1)
ROWS=$(wc -l < "$EVAL_JSONL" 2>/dev/null || echo 0)
[ "$ROWS" -eq 400 ] || { echo "FATAL: eval output incomplete ($ROWS rows)"; exit 1; }
echo "=== eval verified: $ROWS rows ==="

# weights deleted per request (final-checkpoint policy); eval outputs are kept
rm -rf "${RUN_DIR}global_step_30" "${RUN_DIR}eval_all_steps/merged"
echo "=== weights deleted; keeping $EVAL_JSONL ==="
echo "=== done $(date) ==="
