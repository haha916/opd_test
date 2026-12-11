#!/bin/bash
# Control for the stuck + dynamic-FKL arm (SF, 24.93/39.72):
# same dynamic-FKL loss, but on 1,962 RANDOM positions (stratified by
# trajectory, excluding the stuck positions), instead of the stuck mask.
#
# This is a fixed random control by design (an ablation, not a selection rule),
# so it intentionally does NOT use a dynamic mask; the loss itself is dynamic.
#
# Queue: waits for the dynamic high-KL lr=3e-6 eval to finish.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
POS=$REPO/outputs/stuck_twin_20261116/positions_random1962.npz
ROOT=$REPO/outputs/stuck_context_verification_20261116
OUT=$ROOT/random1962_dynfkl
E=$ROOT/eval/random1962_dynfkl
L=$REPO/outputs/logs/stuck_context_verification_20261116
RRKL=$REPO/scripts/analysis/record_checkpoint_rkl_cpu.py
RLOG=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
WAIT=$REPO/outputs/highkl_dyn_lr3e6_20261117/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bcj0kcd3h.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for dynamic high-KL eval ==="
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ -f "$PREV_TASK" ] && grep -qE "ERROR|DONE|timeout waiting" "$PREV_TASK"; then
    echo "[$(date +%H:%M:%S)] previous run ended without $WAIT; proceeding"
    break
  fi
  now=$(date +%s)
  if [ $((now - start)) -gt 43200 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] previous eval done (or skipped); starting random1962_dynfkl"
sleep 60

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi
if [ ! -f "$POS" ]; then
  echo "[$(date +%H:%M:%S)] random mask missing: $POS"
  exit 1
fi

# ---- smoke: 1 step dynamic_fkl on the random mask ----
echo "[$(date +%H:%M:%S)] smoke: random1962 + dynamic_fkl"
rm -rf "$OUT/_smoke"
"$PY" "$S" --positions-npz "$POS" --flag random1962 --loss dynamic_fkl \
  --lr 3e-6 --steps 1 --out-dir "$OUT/_smoke" > "$L/smoke_random1962_dynfkl.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke_random1962_dynfkl.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

# ---- real run: 200 steps ----
echo "[$(date +%H:%M:%S)] START random1962_dynfkl (avail=${avail}G)"
"$PY" "$S" --positions-npz "$POS" --flag random1962 --loss dynamic_fkl \
  --lr 3e-6 --steps 200 --out-dir "$OUT" > "$L/train_random1962_dynfkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_random1962_dynfkl.log"
  exit 1
fi

# ---- eval ----
"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag random1962_dynfkl_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_random1962_dynfkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_random1962_dynfkl.log"
  exit 1
fi

# ---- per-position analysis ----
"$PY" -I "$RRKL" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag random1962 \
  --out-dir "$OUT/checkpoint_rkl" > "$L/rkl_random1962_dynfkl.log" 2>&1 || true
"$PY" -I "$RLOG" --checkpoint "$OUT/step_0200" \
  --positions-npz "$POS" --flag random1962 \
  --out-dir "$OUT/checkpoint_logp" > "$L/logp_random1962_dynfkl.log" 2>&1 || true

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE random1962_dynfkl; weights deleted"
