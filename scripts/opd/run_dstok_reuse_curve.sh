#!/bin/bash
# dstok reuse-curve: marginal value of reusing an old trajectory pool vs
# refreshing it, as a function of how many times the pool has been used.
#
# Mainline: base -> generate pool P0 on the 64 pool questions (n=1, T=1.0)
#           -> train on P0 for 16 steps (1 step = 1 use; batches_per_epoch=1),
#           ckpt after every step.
# Fork at use t in {1,2,4,8,16} from the SAME student M_t (= part 1's design:
# every branch already shared the first t updates on P0):
#   frozen prefixes : 64 held-out DAPO questions rolled out once by M_t (seed 7)
#   arm A (reuse)   : keep training on P0, probes at +1/+2/+4 steps
#   arm C (refresh) : regenerate the pool with M_t on the same questions
#                     (seed 1234), probes at token-matched +1x/+2x/+4x
# Both arms resume from the same gs_t checkpoint (same optimizer state, LR);
# budgets matched in loss tokens like the fork-probe (n1c = round(k*PS_A/PS_C)).
# Readouts per fork:
#   KL(S||T) on the frozen M_t prefixes   -> transfer of old vs fresh supervision
#   KL(S||T) on P0 itself                 -> direct marginal absorption
#   free-generation acc (n=8) at the 4x cumulative budget (+1x extra at t=1/16)
# RKL token-mean throughout, identical to the fork-probe line.
# Re-entrant: every phase is skipped when its outputs already exist.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

ROOT=${RC_ROOT:-/nfs100/OPSD_outputs/analysis/dstok_reuse_curve_20261207}
FP=/nfs100/OPSD_outputs/analysis/dstok_forkprobe_20261206
ITEMS="$FP/items/heldout64.parquet"
SRC_PARQUET=/nfs100/OPSD_outputs/analysis/dapo_state_pool_20261103_114612/selection_k500/selected_64_train.parquet
STUDENT=/workspace/models/models/student
TEACHER=/workspace/models/models/teacher

FORKS="1 2 4 8 16"
ARM_STEPS=4                    # post-fork probe steps for arm A (reuse)
POOL_SEED=1234                 # P0 and all C pools
PREFIX_SEED=7                  # frozen prefixes, same as fork-probe

GPU_LIST=${RC_GPUS:-0,1,2,3}
G0=${GPU_LIST%%,*}
IFS=',' read -ra _ga <<< "$GPU_LIST"
NUM_GPUS=${#_ga[@]}

mkdir -p "$ROOT"/{items,runs,merged,acc,kl,logs,pool_p0}

say () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$ROOT/results.txt"; }
fatal () { say "FATAL: $*"; exit 1; }

# ---------------------------------------------------------------- common env
common_env () {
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
}

wait_free_gpus () {  # block until every GPU in GPU_LIST has >= MIN_FREE_MIB free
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
        say "WARN: waiting for free GPUs (need ${min_free}MiB idle on $GPU_LIST), try $tries"
        sleep 60
    done
    fatal "GPUs $GPU_LIST still busy after 60 min"
}

train_run () {  # run_id total_steps save_freq keep resume_ckpt(or "") pool
    local run_id=$1 total=$2 savef=$3 keep=$4 resume=$5 pool=$6
    wait_free_gpus 8000
    common_env
    export RUN_ID=$run_id
    export OUTPUT_ROOT="$ROOT/runs"
    export TOTAL_TRAINING_STEPS=$total
    export SAVE_FREQ=$savef
    export MAX_ACTOR_CKPT_TO_KEEP=$keep
    if [ -n "$resume" ]; then
        export RESUME_MODE=resume_path
        export RESUME_FROM_PATH=$resume
    else
        export RESUME_MODE=disable
        unset RESUME_FROM_PATH 2>/dev/null || true
    fi
    export TRAIN_FILE_OVERRIDE=$pool
    # batches_per_epoch == 1 -> total_epochs must exceed total_training_steps
    export TOTAL_EPOCHS=200
    bash scripts/opd/train_opd.sh > "$ROOT/logs/train_$run_id.log" 2>&1
    local st=$?
    say "train $run_id (total=$total save=$savef resume=${resume##*/}) exit=$st"
    [ $st -ne 0 ] && fatal "train $run_id failed"
    local tok
    tok=$(grep -m1 -o 'opd/num_tokens:np.float64([0-9.]*' "$ROOT/logs/train_$run_id.log" | grep -o '[0-9.]*$')
    say "  $run_id num_tokens/step=${tok:-unknown}"
}

run_dir () { ls -d "$ROOT/runs/student-$1-"* 2>/dev/null | head -1; }

merge_ckpt () {  # ckpt_dir target_dir
    local ckpt=$1 target=$2
    [ -d "$target" ] && return 0
    [ -d "$ckpt/actor" ] || fatal "merge: no actor dir in $ckpt"
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "$ckpt/actor" --target_dir "$target" \
        > "$ROOT/logs/merge_$(basename "$target").log" 2>&1 \
        || fatal "merge failed: $ckpt -> $target"
    [ -f "$target/config.json" ] || fatal "merge incomplete: $target"
    say "merged $(basename "$target")"
}

pool_per_step () {  # pool_parquet -> per-DP-rank num_tokens per step
    python3 -I - "$1" <<'EOF'
import sys
import pandas as pd
df = pd.read_parquet(sys.argv[1])
print(int(sum(min(len(r), 8192) for r in df.fixed_response_ids) // 2))
EOF
}

# ============================================ phase 0: items + P0 (old pool)
ITEMS_LOCAL="$ROOT/items/heldout64.parquet"
if [ ! -f "$ITEMS_LOCAL" ]; then
    cp "$ITEMS" "$ITEMS_LOCAL" || fatal "copy heldout items"
fi
ITEMS="$ITEMS_LOCAL"

P0="$ROOT/pool_p0/selected_64_dstok_think.parquet"
if [ ! -f "$P0" ]; then
    say "=== phase 0: generate P0 (base rollouts on pool questions, seed $POOL_SEED) ==="
    CUDA_VISIBLE_DEVICES=$G0 python scripts/opd/build_dstok_fixedtraj.py \
        --src-parquet "$SRC_PARQUET" --out-dir "$ROOT/pool_p0" \
        --student "$STUDENT" --seed $POOL_SEED >> "$ROOT/logs/pool_p0.log" 2>&1 \
        || fatal "P0 generation"
fi
PS_A=$(pool_per_step "$P0")
say "P0 per-step (per-rank) = $PS_A"

# ==================================== phase 1: mainline 16 uses of P0
MAIN_ID=rc-stage1-16use
MAIN_DIR=$(run_dir $MAIN_ID)
if [ ! -d "$MAIN_DIR/global_step_16" ]; then
    say "=== phase 1: mainline 16 uses of P0 (ckpt every step) ==="
    train_run $MAIN_ID 16 1 20 "" "$P0"
    MAIN_DIR=$(run_dir $MAIN_ID)
fi
for t in $FORKS; do
    merge_ckpt "$MAIN_DIR/global_step_$t" "$ROOT/merged/stage1_$t"
done

# ============================== phase 2: per-fork prep + arms A/C
for t in $FORKS; do
    FTAG="t$t"
    PREFIX="$ROOT/prefix_$FTAG/selected_64_dstok_think.parquet"
    CPOOL="$ROOT/pools_c/$FTAG/selected_64_dstok_think.parquet"
    if [ ! -f "$PREFIX" ]; then
        say "[$FTAG] frozen prefixes from M_$t (seed $PREFIX_SEED)"
        CUDA_VISIBLE_DEVICES=$G0 python scripts/opd/build_dstok_fixedtraj.py \
            --src-parquet "$ITEMS" --out-dir "$ROOT/prefix_$FTAG" \
            --student "$ROOT/merged/stage1_$t" --seed $PREFIX_SEED \
            >> "$ROOT/logs/prefix_$FTAG.log" 2>&1 || fatal "prefix_$FTAG"
    fi
    if [ ! -f "$CPOOL" ]; then
        say "[$FTAG] arm C pool build from M_$t (seed $POOL_SEED)"
        CUDA_VISIBLE_DEVICES=$G0 python scripts/opd/build_dstok_fixedtraj.py \
            --src-parquet "$SRC_PARQUET" --out-dir "$ROOT/pools_c/$FTAG" \
            --student "$ROOT/merged/stage1_$t" --seed $POOL_SEED \
            >> "$ROOT/logs/poolc_$FTAG.log" 2>&1 || fatal "poolc_$FTAG"
    fi
    PS_C=$(pool_per_step "$CPOOL")
    N1C=$(python3 -I -c "print(max(1, round($PS_A / $PS_C)))")
    N1C4=$(python3 -I -c "print(max(1, round($ARM_STEPS * $PS_A / $PS_C)))")
    say "[$FTAG] PS_A=$PS_A PS_C=$PS_C -> n1c=$N1C n1c4=$N1C4"

    A_END=$((t + ARM_STEPS))
    if [ ! -d "$(run_dir rc-$FTAG-a)/global_step_$A_END" ]; then
        say "[$FTAG] arm A (reuse P0) train +$ARM_STEPS (SAVE_FREQ=1)"
        train_run "rc-$FTAG-a" $A_END 1 8 "$MAIN_DIR/global_step_$t" "$P0"
    fi
    C_END=$((t + N1C4))
    if [ ! -d "$(run_dir rc-$FTAG-c)/global_step_$C_END" ]; then
        say "[$FTAG] arm C (refresh) train +$N1C4 (SAVE_FREQ=1)"
        train_run "rc-$FTAG-c" $C_END 1 8 "$MAIN_DIR/global_step_$t" "$CPOOL"
    fi

    merge_ckpt "$(run_dir rc-$FTAG-a)/global_step_$((t+1))"      "$ROOT/merged/$FTAG/a1"
    merge_ckpt "$(run_dir rc-$FTAG-a)/global_step_$((t+2))"      "$ROOT/merged/$FTAG/a2"
    merge_ckpt "$(run_dir rc-$FTAG-a)/global_step_$A_END"        "$ROOT/merged/$FTAG/a4"
    merge_ckpt "$(run_dir rc-$FTAG-c)/global_step_$((t+N1C))"    "$ROOT/merged/$FTAG/c1"
    merge_ckpt "$(run_dir rc-$FTAG-c)/global_step_$((t+2*N1C))"  "$ROOT/merged/$FTAG/c2"
    merge_ckpt "$(run_dir rc-$FTAG-c)/global_step_$C_END"        "$ROOT/merged/$FTAG/c4"
done

# ================================================ phase 3: free-gen accs
say "=== phase 3: free-generation accs (n=8) ==="
JOBS=()
for t in $FORKS; do
    FTAG="t$t"
    PREFIX="$ROOT/prefix_$FTAG/selected_64_dstok_think.parquet"
    JOBS+=("$FTAG|$FTAG"_"F|$ROOT/merged/stage1_$t|$PREFIX")
    JOBS+=("$FTAG|$FTAG"_"a4|$ROOT/merged/$FTAG/a4|$PREFIX")
    JOBS+=("$FTAG|$FTAG"_"c4|$ROOT/merged/$FTAG/c4|$PREFIX")
done
JOBS+=("t1|t1_a1|$ROOT/merged/t1/a1|$ROOT/prefix_t1/selected_64_dstok_think.parquet")
JOBS+=("t1|t1_c1|$ROOT/merged/t1/c1|$ROOT/prefix_t1/selected_64_dstok_think.parquet")
JOBS+=("ref|teacher|$TEACHER|$ROOT/prefix_t1/selected_64_dstok_think.parquet")

N_ACC=$(ls "$ROOT"/acc/*.json 2>/dev/null | wc -l)
if [ "$N_ACC" -lt ${#JOBS[@]} ]; then
    for gi in "${!_ga[@]}"; do declare -a "_chunk$gi=()"; done
    for i in "${!JOBS[@]}"; do
        gi=$((i % ${#_ga[@]}))
        eval "_chunk$gi+=(\"\${JOBS[$i]}\")"
    done
    for gi in "${!_ga[@]}"; do
        (
            gpu=${_ga[$gi]}
            for job in $(eval "echo \${_chunk$gi[@]}"); do
                IFS='|' read -r fork tag model items <<< "$job"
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
fi

# ==================================================== phase 4: KL passes
say "=== phase 4: KL passes (teacher cached per prefix set) ==="
kl_models_for () {  # ftag -> --model args (names relative to fork)
    local f=$1
    echo "--model F=$ROOT/merged/stage1_${f#t} --model a1=$ROOT/merged/$f/a1 --model a2=$ROOT/merged/$f/a2 --model a4=$ROOT/merged/$f/a4 --model c1=$ROOT/merged/$f/c1 --model c2=$ROOT/merged/$f/c2 --model c4=$ROOT/merged/$f/c4"
}
KLJOBS=()
for t in $FORKS; do
    FTAG="t$t"
    KLJOBS+=("$FTAG|heldout|$ROOT/prefix_$FTAG/selected_64_dstok_think.parquet")
    KLJOBS+=("$FTAG|p0|$P0")
done

N_KL=$(ls "$ROOT"/kl/*.pt 2>/dev/null | wc -l)
if [ "$N_KL" -lt ${#KLJOBS[@]} ]; then
    for gi in "${!_ga[@]}"; do declare -a "_kchunk$gi=()"; done
    for i in "${!KLJOBS[@]}"; do
        gi=$((i % ${#_ga[@]}))
        eval "_kchunk$gi+=(\"\${KLJOBS[$i]}\")"
    done
    for gi in "${!_ga[@]}"; do
        (
            gpu=${_ga[$gi]}
            for job in $(eval "echo \${_kchunk$gi[@]}"); do
                IFS='|' read -r ftag set data <<< "$job"
                [ -f "$ROOT/kl/${ftag}_${set}.pt" ] && continue
                CUDA_VISIBLE_DEVICES=$gpu python scripts/eval/analyze_teacher_eval_token_probabilities.py \
                    --data "$data" --teacher "$TEACHER" \
                    $(kl_models_for "$ftag") \
                    --out "$ROOT/kl/${ftag}_${set}.pt" --max-response-length 8192 \
                    > "$ROOT/logs/kl_${ftag}_${set}.log" 2>&1 \
                    && say "KL done: ${ftag}_${set}" \
                    || say "WARN: KL ${ftag}_${set} failed (logs/kl_${ftag}_${set}.log)"
            done
        ) > "$ROOT/logs/klworker_$gi.log" 2>&1 &
        declare "_klpid$gi=$!"
    done
    for gi in "${!_ga[@]}"; do eval "wait \$_klpid$gi"; done
fi

# ========================================================== phase 5: report
say "=== phase 5: summarize ==="
python scripts/eval/summarize_dstok_reuse_curve.py --root "$ROOT" \
    >> "$ROOT/results.txt" 2>&1 || fatal "summarize"

# ========================================================= phase 6: cleanup
if [ "${KEEP_RUNS:-0}" != "1" ]; then
    say "=== phase 6: cleanup run dirs (KEEP_RUNS=1 to disable) ==="
    du -sh "$ROOT/runs" >> "$ROOT/results.txt" 2>/dev/null
    rm -rf "$ROOT/runs"
fi

say "=== dstok reuse-curve done ==="
