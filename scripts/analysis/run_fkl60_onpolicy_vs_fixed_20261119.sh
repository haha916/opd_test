#!/bin/bash
# 60-step normal (on-policy) FKL vs fixed-trajectory FKL, same eval protocol.
#
#   A) on-policy FKL : verl OPD, loss_type=forward_kl (full-vocab FKL),
#                      Qwen3-1.7B <- Qwen3-4B-Instruct-2507, non-thinking,
#                      lr 3e-6, batch 16, 60 steps, only the step-60 checkpoint.
#   B) fixed-trajectory FKL : train_fixed_pool_position_mask_loss.py
#                      --all-positions --loss fkl, lr 3e-6, batch 64, 60 steps.
#
# Both are evaluated with scripts/eval/eval_ckpt_full.sh:
#   - aime24/25/amc23, n=4, 32k, T=1.0, top_p=1.0, top_k=-1, base tokenizer
#   - held-out full-vocab RKL/FKL on selected_repl_64 (zero overlap with the
#     fixed-pool training trajectories)
# Weights are deleted immediately after evaluation (only eval JSONs/logs kept).
#
# Waits for the GPU to be free (the dynfkl_t5_s5 eval currently occupies it).
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507
DATA=/root/autodl-tmp/models/datasets
STAMP=20261119

ON_ROOT=$REPO/outputs/fkl_onpolicy_60_$STAMP
FIX_ROOT=$REPO/outputs/fkl_fixed_60_$STAMP
LOG=$REPO/outputs/logs/fkl60_$STAMP
RESULT=$REPO/outputs/fkl60_$STAMP/result.json
mkdir -p "$ON_ROOT/eval" "$FIX_ROOT/eval" "$LOG" "$(dirname "$RESULT")"

export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PATH=/root/miniconda3/envs/verl_opd/bin:$PATH
export VIRTUAL_ENV=/root/miniconda3/envs/verl_opd
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG/main.log"; }

# ---------------------------------------------------------------------------
# 1) Wait for the GPU
# ---------------------------------------------------------------------------
log "waiting for a free GPU (need <4 GiB used)"
start=$(date +%s)
while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "${used:-}" ] && [ "$used" -lt 4096 ]; then
        log "GPU free (used=${used} MiB)"
        break
    fi
    now=$(date +%s)
    if [ $((now - start)) -gt 43200 ]; then
        log "timeout waiting for GPU; abort"
        exit 4
    fi
    sleep 60
done
sleep 10

avail=$(df -BG "$REPO" | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 6 ]; then
    log "only ${avail}G free; abort"
    exit 2
fi

stop_ray() { ray stop >/dev/null 2>&1 || true; }

# ---------------------------------------------------------------------------
# 2) On-policy FKL
# ---------------------------------------------------------------------------
run_onpolicy() {
    local steps=$1 opd_size=$2 run_id=$3 out_root=$4 max_tok=$5 save_freq=$6 keep=$7
    MODEL_PATH="$BASE" \
    TEACHER_MODEL_PATH="$TEACHER" \
    DATA_DIR="$DATA" \
    OUTPUT_ROOT="$out_root" \
    RUN_ID="$run_id" \
    LEARNING_RATE=3e-6 \
    TRAIN_BATCH_SIZE=16 \
    PPO_MINI_BATCH_SIZE=16 \
    PPO_MICRO_BATCH_SIZE_PER_GPU=1 \
    TOTAL_TRAINING_STEPS="$steps" \
    TOTAL_EPOCHS=1 \
    OPD_TRAIN_SIZE="$opd_size" \
    SAVE_FREQ="$save_freq" \
    MAX_ACTOR_CKPT_TO_KEEP="$keep" \
    PLATEAU_ENABLE=False \
    TEST_FREQ=-1 \
    OPD_LOSS_TYPE=forward_kl \
    ENABLE_THINKING=False \
    MAX_PROMPT_LENGTH=2048 \
    MAX_RESPONSE_LENGTH=16382 \
    TRAIN_RESPONSE_LENGTH=7168 \
    EVAL_RESPONSE_LENGTH=16382 \
    GPU_MEM_UTIL=0.45 \
    USE_REMOVE_PADDING=True \
    ATTN_IMPL="" \
    FREEZE_LM_HEAD=False \
    bash "$REPO/scripts/opd/train_opd_sample.sh"
}

log "=== smoke: on-policy FKL, 1 step, batch 16 ==="
stop_ray
SMOKE_ROOT=$REPO/outputs/fkl_smoke_$STAMP
rm -rf "$SMOKE_ROOT"
if run_onpolicy 1 5120 fklsmoke60 "$SMOKE_ROOT" 8192 1 1 > "$LOG/onpolicy_smoke.log" 2>&1; then
    smoke_ckpt=$(find "$SMOKE_ROOT" -path "*global_step_1/actor/huggingface/config.json" | head -1)
    if [ -n "$smoke_ckpt" ]; then
        log "smoke OK -> $smoke_ckpt"
        rm -rf "$SMOKE_ROOT"
    else
        log "smoke produced no checkpoint; see $LOG/onpolicy_smoke.log"
        tail -30 "$LOG/onpolicy_smoke.log" | tee -a "$LOG/main.log"
        rm -rf "$SMOKE_ROOT"
        return 1
    fi
else
    log "smoke FAILED; see $LOG/onpolicy_smoke.log"
    tail -40 "$LOG/onpolicy_smoke.log" | tee -a "$LOG/main.log"
    rm -rf "$SMOKE_ROOT"
    return 1
fi

ON_OK=0
log "=== on-policy FKL: 60 steps, batch 16, lr 3e-6 ==="
stop_ray
if run_onpolicy 60 5120 fkl60 "$REPO/outputs" 8192 60 1 > "$LOG/onpolicy_train.log" 2>&1; then
    ON_RUN=$(find "$REPO/outputs" -maxdepth 1 -type d -name "*-fkl60-OPD-forward_kl-*" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
    ON_CKPT="$ON_RUN/global_step_60/actor/huggingface"
    if [ -f "$ON_CKPT/config.json" ]; then
        log "on-policy checkpoint: $ON_CKPT"
        if bash "$REPO/scripts/eval/eval_ckpt_full.sh" \
            --model-path "$ON_CKPT" --tag fkl_onpolicy_60_T1p1 \
            --out-dir "$ON_ROOT/eval" --n 4 --max-tokens 32768 --max-model-len 34000 \
            > "$LOG/onpolicy_eval.log" 2>&1; then
            ON_OK=1
            log "on-policy eval done"
        else
            log "on-policy eval FAILED; see $LOG/onpolicy_eval.log"
            tail -30 "$LOG/onpolicy_eval.log" | tee -a "$LOG/main.log"
        fi
        rm -rf "$ON_RUN"
        log "on-policy weights deleted"
    else
        log "on-policy checkpoint missing under $ON_RUN"
        tail -30 "$LOG/onpolicy_train.log" | tee -a "$LOG/main.log"
        rm -rf "$ON_RUN"
    fi
else
    log "on-policy training FAILED; see $LOG/onpolicy_train.log"
    tail -40 "$LOG/onpolicy_train.log" | tee -a "$LOG/main.log"
fi

# ---------------------------------------------------------------------------
# 3) Fixed-trajectory FKL
# ---------------------------------------------------------------------------
FIX_OK=0
log "=== fixed-trajectory FKL: 60 steps, batch 64, lr 3e-6 ==="
rm -rf "$FIX_ROOT/train"
if "$PY" "$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py" \
    --all-positions --loss fkl --steps 60 --lr 3e-6 \
    --out-dir "$FIX_ROOT/train" > "$LOG/fixed_train.log" 2>&1; then
    FIX_CKPT="$FIX_ROOT/train/step_0060"
    if [ -f "$FIX_CKPT/config.json" ]; then
        log "fixed-pool checkpoint: $FIX_CKPT"
        if bash "$REPO/scripts/eval/eval_ckpt_full.sh" \
            --model-path "$FIX_CKPT" --tag fkl_fixed_60_T1p1 \
            --out-dir "$FIX_ROOT/eval" --n 4 --max-tokens 32768 --max-model-len 34000 \
            > "$LOG/fixed_eval.log" 2>&1; then
            FIX_OK=1
            log "fixed-pool eval done"
        else
            log "fixed-pool eval FAILED; see $LOG/fixed_eval.log"
            tail -30 "$LOG/fixed_eval.log" | tee -a "$LOG/main.log"
        fi
        rm -rf "$FIX_CKPT"
        log "fixed-pool weights deleted"
    else
        log "fixed-pool checkpoint missing"
        tail -30 "$LOG/fixed_train.log" | tee -a "$LOG/main.log"
    fi
else
    log "fixed-pool training FAILED; see $LOG/fixed_train.log"
    tail -40 "$LOG/fixed_train.log" | tee -a "$LOG/main.log"
fi

# ---------------------------------------------------------------------------
# 4) Combined result
# ---------------------------------------------------------------------------
"$PY" - "$RESULT" "$ON_ROOT/eval" "$FIX_ROOT/eval" "$ON_OK" "$FIX_OK" <<'PY'
import json, os, sys

result_path, on_dir, fix_dir, on_ok, fix_ok = sys.argv[1:6]

def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None

def arm(d, ok):
    if ok != "1":
        return None
    bench = load(os.path.join(d, "all_summary.json"))
    hold = load(os.path.join(d, "holdout_kl.json"))
    out = {"bench": bench, "holdout": hold}
    if bench:
        out["macro_acc"] = bench.get("macro_acc_mean")
        out["macro_pass"] = bench.get("macro_pass_n")
    if hold:
        models = hold.get("models", {})
        out["heldout_rkl_reduction"] = models.get("arm", {}).get("rkl_reduction")
        out["heldout_fkl_reduction"] = models.get("arm", {}).get("fkl_reduction")
    return out

out = {"onpolicy": arm(on_dir, on_ok), "fixed": arm(fix_dir, fix_ok),
       "eval_temperature": 1.0, "eval_top_p": 1.0, "eval_top_k": -1,
       "eval_n": 4, "max_tokens": 32768}
with open(result_path, "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"{'arm':<10} {'macro_acc':>10} {'macro_pass':>10} {'rkl_red':>8} {'fkl_red':>8}")
for name in ("onpolicy", "fixed"):
    a = out[name]
    if a is None:
        print(f"{name:<10} {'-':>10} {'-':>10} {'-':>8} {'-':>8}")
    else:
        print(f"{name:<10} {a.get('macro_acc', float('nan')):>10.4f} "
              f"{a.get('macro_pass', float('nan')):>10.4f} "
              f"{a.get('heldout_rkl_reduction', float('nan')):>8.3f} "
              f"{a.get('heldout_fkl_reduction', float('nan')):>8.3f}")
PY
cat "$RESULT"
log "DONE (onpolicy_ok=$ON_OK fixed_ok=$FIX_OK); result: $RESULT"
