#!/bin/bash
# All-position dynamic FKL, 200 steps.
#
# At every step and every position: if there exists a teacher token with
# p_T > 0.01 whose student probability is < 0.01, use FKL at that position;
# otherwise use RKL.  All 86,803 positions are eligible (no position mask).
#
# Same protocol as the other 200-step arms: fixed 64 trajectories, lr 1e-6,
# wd 0.01, bs 64, grad clip 1.0, seed 0; eval aime24/25/amc23, n=4, 32k,
# non-thinking, base tokenizer; delete weights after successful eval.
#
# Queue: after the dynamic high-KL lr=3e-6 eval (random1962 control is paused).
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
POS=$REPO/outputs/allpos_dynfkl_200_20261117/positions_allpos.npz
OUT=$REPO/outputs/allpos_dynfkl_200_20261117/train
E=$REPO/outputs/allpos_dynfkl_200_20261117/eval
L=$REPO/outputs/logs/allpos_dynfkl_200_20261117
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
echo "[$(date +%H:%M:%S)] previous eval done (or skipped); starting allpos_dynfkl"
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
  echo "[$(date +%H:%M:%S)] allpos mask missing: $POS"
  exit 1
fi

# ---- smoke: 1 step all-position dynamic FKL ----
echo "[$(date +%H:%M:%S)] smoke: allpos + dynamic_fkl"
rm -rf "$OUT/_smoke"
"$PY" "$S" --positions-npz "$POS" --flag allpos --loss dynamic_fkl \
  --lr 3e-6 --steps 1 --out-dir "$OUT/_smoke" > "$L/smoke_allpos_dynfkl.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke_allpos_dynfkl.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

# ---- real run: 200 steps ----
echo "[$(date +%H:%M:%S)] START allpos_dynfkl (avail=${avail}G)"
"$PY" "$S" --positions-npz "$POS" --flag allpos --loss dynamic_fkl \
  --lr 3e-6 --steps 200 --out-dir "$OUT" > "$L/train_allpos_dynfkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_allpos_dynfkl.log"
  exit 1
fi

# ---- eval ----
"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag allpos_dynfkl_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_allpos_dynfkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_allpos_dynfkl.log"
  exit 1
fi

"$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$REPO/outputs/allpos_dynfkl_200_20261117/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2]))
json.dump({"first":rows[0],"last":rows[-1],"eval":ev},open(sys.argv[3],"w"),indent=2)
print(json.dumps({"first":rows[0],"last":rows[-1],"eval":ev},indent=2))
PY

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE allpos_dynfkl; weights deleted"
