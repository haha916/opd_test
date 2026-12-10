#!/bin/bash
# dstok rolling-pool comparison (part 3 of the reuse-curve plan).
#
# All arms train from base on the P0 pool questions (RKL token-mean, lr3e-6,
# bs64, n=1, 8192, 60 steps) differing ONLY in the rollout schedule:
#   roll4full   full-batch refresh every 4 steps (OPD_ROLLOUT_FREQ=4);
#               64 gens / 4 steps = 16 gens per step, 960 total
#   rolling25   25% of the pool regenerated every step, always the oldest
#               quarter (opd.rolling_refresh=0.25); 16 gens per step, 960 total
#               -> generation cost IDENTICAL to roll4full
#   opbase      fully on-policy baseline (OPD_ROLLOUT_FREQ=1); 64 gens/step,
#               3840 total -> 4x generation cost, the reference ceiling
# Training tokens are the same for all arms (64 rows per step).
# Readouts per arm at step 60: held-out 64q acc (n=8), KL(S||T) on the arm's
# own frozen prefixes (seed 7), teacher reference acc on the same prefixes,
# plus the per-step training KL curves already logged by the trainer.
# Sequential arms (2 GPUs assumed); evals parallel across GPU_LIST.
# Re-entrant: every phase is skipped when its outputs already exist.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

ROOT=${RP_ROOT:-/nfs100/OPSD_outputs/analysis/dstok_rolling_pool_20261207}
RC=/nfs100/OPSD_outputs/analysis/dstok_reuse_curve_20261207
P0_FULL="$RC/pool_p0/selected_64_dstok_think.parquet"
ITEMS="$RC/items/heldout64.parquet"
STUDENT=/workspace/models/models/student
TEACHER=/workspace/models/models/teacher
STEPS=60

GPU_LIST=${RP_GPUS:-6,7}
G0=${GPU_LIST%%,*}
IFS=',' read -ra _ga <<< "$GPU_LIST"
NUM_GPUS=${#_ga[@]}

mkdir -p "$ROOT"/{runs,merged,acc,kl,logs,prefix}

say () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$ROOT/results.txt"; }
fatal () { say "FATAL: $*"; exit 1; }

wait_free_gpus () {
    local min_free=${1:-20000} tries=0
    while [ $tries -lt 60 ]; do
        local ok=1
        for g in ${GPU_LIST//,/ }; do
            local used
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null || echo 99999)
            [ "$used" -lt "$min_free" ] || { ok=0; break; }
        done
        [ "$ok" = 1 ] && return 0
        tries=$((tries + 1))
        say "WARN: waiting for free GPUs ($GPU_LIST), try $tries"
        sleep 60
    done
    fatal "GPUs $GPU_LIST still busy after 60 min"
}

train_arm () {  # arm_id extra_env...
    local arm=$1; shift
    local dir
    dir=$(ls -d "$ROOT/runs/student-$arm-"* 2>/dev/null | head -1)
    if [ -d "$dir/global_step_$STEPS" ]; then
        return 0
    fi
    wait_free_gpus 8000
    export MODEL_PATH=$STUDENT
    export TEACHER_MODEL_PATH=$TEACHER
    export OPD_LOSS_TYPE=reverse_kl
    export OPD_LOSS_NORMALIZE=token
    export OPD_SKIP_VALIDATION=True
    export TRAIN_BATCH_SIZE=64
    export PPO_MINI_BATCH_SIZE=64
    export PPO_MICRO_BATCH_SIZE_PER_GPU=1
    export LEARNING_RATE=3e-6
    export MAX_RESPONSE_LENGTH=8192
    export ROLLOUT_N=1
    export NUM_GPUS=$NUM_GPUS
    export TEST_FREQ=0
    export CUDA_VISIBLE_DEVICES=$GPU_LIST
    export RUN_ID=$arm
    export OUTPUT_ROOT="$ROOT/runs"
    export TOTAL_TRAINING_STEPS=$STEPS
    export SAVE_FREQ=0
    export MAX_ACTOR_CKPT_TO_KEEP=1
    export RESUME_MODE=disable
    export TRAIN_FILE_OVERRIDE=$P0
    export TOTAL_EPOCHS=200
    env "$@" bash scripts/opd/train_opd.sh > "$ROOT/logs/train_$arm.log" 2>&1
    local st=$?
    local tok
    tok=$(grep -m1 -o 'opd/num_tokens:np.float64([0-9.]*' "$ROOT/logs/train_$arm.log" | grep -o '[0-9.]*$')
    say "train $arm exit=$st num_tokens/step=${tok:-unknown}"
    [ $st -ne 0 ] && fatal "train $arm failed"
}

merge_arm () {  # arm_id target_name
    local arm=$1 target="$ROOT/merged/$2"
    [ -d "$target" ] && return 0
    local dir
    dir=$(ls -d "$ROOT/runs/student-$arm-"* 2>/dev/null | head -1)
    [ -d "$dir/global_step_$STEPS/actor" ] || fatal "merge $arm: no ckpt"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "$dir/global_step_$STEPS/actor" --target_dir "$target" \
        > "$ROOT/logs/merge_$2.log" 2>&1 \
        || fatal "merge failed: $arm"
    [ -f "$target/config.json" ] || fatal "merge incomplete: $arm"
    say "merged $2"
}

# ------------------------------------------ phase 0: prompts-only parquet
# The P0 pool carries fixed_response_ids + agent_name=fixed_trajectory_agent,
# which routes every row to the replay loop (no generation at all). All three
# arms here need REAL generation, so strip those columns and keep the prompts.
P0="$ROOT/p0_prompts.parquet"
if [ ! -f "$P0" ]; then
    say "=== phase 0: strip P0 to prompts-only parquet ==="
    python3 -I - "$P0_FULL" "$P0" <<'EOF' >> "$ROOT/logs/p0_prompts.log" 2>&1 || fatal "prompts-only parquet"
import sys
import pandas as pd
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_parquet(src)
df = df.drop(columns=[c for c in ("fixed_prompt_ids", "fixed_response_ids", "agent_name") if c in df.columns])
df.to_parquet(dst)
print(f"wrote {dst}: rows={len(df)} cols={list(df.columns)}")
EOF
fi

# ----------------------------------------------------- phase 1: three arms
say "=== phase 1: arms (steps=$STEPS, gpus=$GPU_LIST) ==="
train_arm roll4full OPD_ROLLOUT_FREQ=4 OPD_ROLLING_REFRESH=0.0
merge_arm roll4full roll4full
train_arm rolling25 OPD_ROLLOUT_FREQ=1 OPD_ROLLING_REFRESH=0.25
merge_arm rolling25 rolling25
train_arm opbase OPD_ROLLOUT_FREQ=1 OPD_ROLLING_REFRESH=0.0
merge_arm opbase opbase

# ------------------------------------------ phase 2: prefixes from each arm
for arm in roll4full rolling25 opbase; do
    if [ ! -f "$ROOT/prefix/$arm/selected_64_dstok_think.parquet" ]; then
        say "[$arm] frozen prefixes from its step-$STEPS model (seed 7)"
        CUDA_VISIBLE_DEVICES=$G0 python scripts/opd/build_dstok_fixedtraj.py \
            --src-parquet "$ITEMS" --out-dir "$ROOT/prefix/$arm" \
            --student "$ROOT/merged/$arm" --seed 7 \
            >> "$ROOT/logs/prefix_$arm.log" 2>&1 || fatal "prefix $arm"
    fi
done

# ------------------------------------------------------- phase 3: accs n=8
say "=== phase 3: free-generation accs (n=8) ==="
JOBS=()
for arm in roll4full rolling25 opbase; do
    JOBS+=("$arm|$ROOT/merged/$arm|$ROOT/prefix/$arm/selected_64_dstok_think.parquet")
done
# teacher reference on each arm's prefix set (same questions, rollouts differ)
for arm in roll4full rolling25 opbase; do
    JOBS+=("teacher_$arm|$TEACHER|$ROOT/prefix/$arm/selected_64_dstok_think.parquet")
done

for gi in "${!_ga[@]}"; do declare -a "_chunk$gi=()"; done
for i in "${!JOBS[@]}"; do
    gi=$((i % ${#_ga[@]}))
    eval "_chunk$gi+=(\"\${JOBS[$i]}\")"
done
for gi in "${!_ga[@]}"; do
    (
        gpu=${_ga[$gi]}
        for job in $(eval "echo \${_chunk$gi[@]}"); do
            IFS='|' read -r tag model items <<< "$job"
            [ -f "$ROOT/acc/$tag.json" ] && continue
            CUDA_VISIBLE_DEVICES=$gpu python scripts/eval/eval_dstok_heldout_acc.py \
                --model "$model" --items "$items" --out "$ROOT/acc/$tag.json" \
                > "$ROOT/logs/acc_$tag.log" 2>&1 \
                && grep -h 'HELDOUT_ACC' "$ROOT/logs/acc_$tag.log" | sed "s/^/[$tag] /" >> "$ROOT/results.txt" \
                || say "WARN: freegen $tag failed (logs/acc_$tag.log)"
        done
    ) > "$ROOT/logs/accworker_$gi.log" 2>&1 &
    declare "_accpid$gi=$!"
done
for gi in "${!_ga[@]}"; do eval "wait \$_accpid$gi"; done

# --------------------------------------------------------- phase 4: KL passes
say "=== phase 4: KL passes on own prefixes ==="
for arm in roll4full rolling25 opbase; do
    [ -f "$ROOT/kl/${arm}_heldout.pt" ] && continue
    CUDA_VISIBLE_DEVICES=$G0 python scripts/eval/analyze_teacher_eval_token_probabilities.py \
        --data "$ROOT/prefix/$arm/selected_64_dstok_think.parquet" --teacher "$TEACHER" \
        --model "$arm=$ROOT/merged/$arm" \
        --out "$ROOT/kl/${arm}_heldout.pt" --max-response-length 8192 \
        > "$ROOT/logs/kl_$arm.log" 2>&1 \
        && say "KL done: $arm" || say "WARN: KL $arm failed (logs/kl_$arm.log)"
done

# ---------------------------------------------------------- phase 5: report
say "=== phase 5: summarize ==="
python3 -I - "$ROOT" <<'EOF' >> "$ROOT/results.txt" 2>&1
import json, sys, torch
from pathlib import Path
root = Path(sys.argv[1])
arms = ["roll4full", "rolling25", "opbase"]
accs = {}
for p in sorted((root / "acc").glob("*.json")):
    accs[p.stem] = json.loads(p.read_text())
print("== held-out 64q acc (n=8, T=1.0) ==")
print(f"  {'model':<14} {'acc':>7} {'sem':>6} {'boxed':>7} {'trunc':>7} {'charlen':>8}")
for tag, d in accs.items():
    print(f"  {tag:<14} {100*d['acc']:7.2f} {100*d['acc_sem']:6.2f} {100*d['boxed_rate']:7.2f} "
          f"{100*d['truncated_rate']:7.2f} {d['charlen_mean']:8.0f}")
print("\n== KL(S||T) on own prefixes ==")
for arm in arms:
    p = root / "kl" / f"{arm}_heldout.pt"
    if not p.exists():
        continue
    out = torch.load(p, map_location="cpu", weights_only=False)
    ht = out["teacher"]["H_T"]; hi = ht >= 0.8
    for name, cols in out["models"].items():
        kl = cols["kl_ST"].float()
        print(f"  {arm:<10} tokens={ht.numel()} hient={int(hi.sum())} "
              f"KL_ST={float(kl.mean()):.4f} hi={float(kl[hi].mean()):.4f} "
              f"KL_TS={float(cols['kl_TS'].float().mean()):.4f} "
              f"H_S={float(cols['H_S'].float().mean()):.4f}")
print("\n== training num_tokens/step (from logs) ==")
import re
for arm in arms:
    log = (root / "logs" / f"train_{arm}.log")
    if log.exists():
        toks = re.findall(r"opd/num_tokens:np\.float64\(([0-9.]+)\)", log.read_text())
        if toks:
            vals = [float(t) for t in toks]
            print(f"  {arm:<10} first={vals[0]:.0f} mean={sum(vals)/len(vals):.0f} n={len(vals)}")
EOF

say "=== dstok rolling-pool done ==="
