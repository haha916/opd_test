#!/bin/bash
# Dynamic asym top-10% arm, lr 3e-6, 200 steps.
#
# At every step: compute current full-vocab
#   covT_S = sum_v p_T(v) * 1[p_S(v) > 0.05]
#   covS_T = sum_v p_S(v) * 1[p_T(v) > 0.05]
#   asym   = covT_S - covS_T
# and train RKL only on the global top 10% positions by asym.
#
# Same protocol as the other 200-step arms: fixed 64 trajectories, wd 0.01,
# bs 64, grad clip 1.0, seed 0; eval aime24/25/amc23, n=4, 32k, non-thinking,
# base tokenizer; delete weights after successful eval.
#
# Queue: after the all-position dynamic FKL arm.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_asym.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
OUT=$REPO/outputs/dyn_asym_top10_lr3e6_20261117/train
E=$REPO/outputs/dyn_asym_top10_lr3e6_20261117/eval
L=$REPO/outputs/logs/dyn_asym_top10_lr3e6_20261117
WAIT=$REPO/outputs/allpos_dynfkl_200_20261117/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/b7lmivm89.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for allpos dynamic-FKL eval ==="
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
echo "[$(date +%H:%M:%S)] previous eval done (or skipped); starting dyn_asym_top10"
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

# ---- smoke: 1 step ----
echo "[$(date +%H:%M:%S)] smoke: dynamic asym top10"
rm -rf "$OUT/_smoke"
"$PY" "$S" --steps 1 --lr 3e-6 --top-frac 0.10 --support-threshold 0.05 \
  --out-dir "$OUT/_smoke" > "$L/smoke_dyn_asym_top10.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke_dyn_asym_top10.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

# ---- real run: 200 steps ----
echo "[$(date +%H:%M:%S)] START dyn_asym_top10 (avail=${avail}G)"
"$PY" "$S" --steps 200 --lr 3e-6 --top-frac 0.10 --support-threshold 0.05 \
  --out-dir "$OUT" > "$L/train_dyn_asym_top10.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_dyn_asym_top10.log"
  exit 1
fi

# ---- eval ----
"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag dyn_asym_top10_lr3e6_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_dyn_asym_top10.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_dyn_asym_top10.log"
  exit 1
fi

"$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$REPO/outputs/dyn_asym_top10_lr3e6_20261117/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2]))
json.dump({"first":rows[0],"last":rows[-1],"eval":ev},open(sys.argv[3],"w"),indent=2)
print(json.dumps({"first":rows[0],"last":rows[-1],"eval":ev},indent=2))
PY

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE dyn_asym_top10; weights deleted"
