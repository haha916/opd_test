#!/bin/bash
# KL-only recovery for the dstok reuse-curve experiment (phase 4+5 of
# run_dstok_reuse_curve.sh). The training run dirs were already cleaned, and
# the main script's skip guards key off them, so re-running it would retrain.
# This script only reads the existing merged checkpoints and is resumable:
# every job is skipped when its <root>/kl/<fork>_<set>.pt already exists.
#
# Usage: setsid nohup bash scripts/opd/run_dstok_reuse_curve_kl_only.sh \
#            > <root>/logs/klonly_nohup.log 2>&1 < /dev/null &
# Env: RC_ROOT, RC_GPUS (default 4), RC_MIN_FREE_MIB (default 30000)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

ROOT=${RC_ROOT:-/nfs100/OPSD_outputs/analysis/dstok_reuse_curve_20261207}
TEACHER=/workspace/models/models/teacher
FORKS=(1 2 4 8 16)
GPU_LIST=${RC_GPUS:-4}
IFS=',' read -ra GPU_ARR <<< "$GPU_LIST"
MIN_FREE=${RC_MIN_FREE_MIB:-30000}

mkdir -p "$ROOT/kl" "$ROOT/logs"

say () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$ROOT/results.txt"; }

wait_free () {  # gpu_idx; block until it has MIN_FREE MiB free (max 2h)
    local g=$1 tries=0 total used free
    while [ $tries -lt 120 ]; do
        total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$g" 2>/dev/null || echo 0)
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null || echo 999999)
        free=$((total - used))
        [ "$free" -ge "$MIN_FREE" ] && return 0
        say "waiting GPU $g (free=${free}MiB, need >=${MIN_FREE})"
        tries=$((tries + 1))
        sleep 60
    done
    return 1
}

# KL(student)||teacher on the frozen trajectories; 7 students + teacher (as in
# the original phase 4: F/a1/a2/a4/c1/c2/c4 relative to each fork).
run_one () {  # fork setname gpu
    local f=$1 setname=$2 g=$3
    local out="$ROOT/kl/${f}_${setname}.pt"
    if [ -f "$out" ]; then
        say "KL skip existing ${f}_${setname}"
        return 0
    fi
    local data
    if [ "$setname" = heldout ]; then
        data="$ROOT/prefix_$f/selected_64_dstok_think.parquet"
    else
        data="$ROOT/pool_p0/selected_64_dstok_think.parquet"
    fi
    local attempt st
    for attempt in 1 2 3; do
        wait_free "$g" || { say "WARN: GPU $g never free for ${f}_${setname}"; return 1; }
        say "KL start ${f}_${setname} (GPU $g, attempt $attempt)"
        CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            python scripts/eval/analyze_teacher_eval_token_probabilities.py \
            --data "$data" --teacher "$TEACHER" \
            --model F="$ROOT/merged/stage1_${f#t}" \
            --model a1="$ROOT/merged/$f/a1" \
            --model a2="$ROOT/merged/$f/a2" \
            --model a4="$ROOT/merged/$f/a4" \
            --model c1="$ROOT/merged/$f/c1" \
            --model c2="$ROOT/merged/$f/c2" \
            --model c4="$ROOT/merged/$f/c4" \
            --out "$out" --max-response-length 8192 \
            > "$ROOT/logs/kl_${f}_${setname}.log" 2>&1
        st=$?
        if [ $st -eq 0 ] && [ -f "$out" ]; then
            say "KL done: ${f}_${setname}"
            return 0
        fi
        say "WARN: KL ${f}_${setname} failed (exit=$st, attempt $attempt)"
        sleep 30
    done
    return 1
}

JOBS=()
for t in "${FORKS[@]}"; do
    JOBS+=("t${t}|heldout")
    JOBS+=("t${t}|p0")
done

say "=== KL-only recovery: ${#JOBS[@]} jobs on GPU(s) $GPU_LIST ==="
for gi in "${!GPU_ARR[@]}"; do
    declare -a "_chunk$gi=()"
done
for i in "${!JOBS[@]}"; do
    gi=$((i % ${#GPU_ARR[@]}))
    eval "_chunk$gi+=(\"\${JOBS[$i]}\")"
done
for gi in "${!GPU_ARR[@]}"; do
    (
        gpu=${GPU_ARR[$gi]}
        for job in $(eval "echo \${_chunk$gi[@]}"); do
            IFS='|' read -r f setname <<< "$job"
            run_one "$f" "$setname" "$gpu"
        done
    ) > "$ROOT/logs/klonly_worker_$gi.log" 2>&1 &
    declare "_pid$gi=$!"
done
for gi in "${!GPU_ARR[@]}"; do eval "wait \$_pid$gi"; done

say "=== summarize ==="
python scripts/eval/summarize_dstok_reuse_curve.py --root "$ROOT" >> "$ROOT/results.txt" 2>&1 \
    && say "summarize ok" || say "WARN: summarize failed"
say "=== KL-only recovery done ==="
