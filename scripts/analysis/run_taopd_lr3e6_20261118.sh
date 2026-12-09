#!/bin/bash
# TA-OPD (arXiv 2605.26844) dynamic teachability arm, lr 3e-6, 200 steps.
#
# Each step: top-K student/teacher support (K=16), union renormalized
#   D = KL(p_T||p_S) on the union, C = teacher mass on student top-K,
#   score = Norm_5-95(D) * Norm_5-95(C);
# keep top 5% by teachability, train RKL only there.  Mask recomputed each step.
#
# Same protocol: fixed 64 trajectories, lr 3e-6, wd 0.01, bs 64, seed 0;
# eval aime24/25/amc23, n=4, 32k, non-thinking, base tokenizer; delete weights.
#
# Queue: after dyn_highkl_top1.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_taopd.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
OUT=$REPO/outputs/taopd_lr3e6_20261118/train
E=$REPO/outputs/taopd_lr3e6_20261118/eval
L=$REPO/outputs/logs/taopd_lr3e6_20261118
WAIT=$REPO/outputs/dyn_highkl_top1_lr3e6_20261118/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bc33v0v64.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for dyn_highkl_top1 eval ==="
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
echo "[$(date +%H:%M:%S)] previous eval done (or skipped); starting TA-OPD"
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

echo "[$(date +%H:%M:%S)] smoke: TA-OPD teachability"
rm -rf "$OUT/_smoke"
"$PY" "$S" --steps 1 --lr 3e-6 --top-frac 0.05 --topk 16 \
  --out-dir "$OUT/_smoke" > "$L/smoke_taopd.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke_taopd.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

echo "[$(date +%H:%M:%S)] START TA-OPD (avail=${avail}G)"
"$PY" "$S" --steps 200 --lr 3e-6 --top-frac 0.05 --topk 16 \
  --out-dir "$OUT" > "$L/train_taopd.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_taopd.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag taopd_lr3e6_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_taopd.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_taopd.log"
  exit 1
fi

"$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$REPO/outputs/taopd_lr3e6_20261118/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2]))
json.dump({"first":rows[0],"last":rows[-1],"eval":ev},open(sys.argv[3],"w"),indent=2)
print(json.dumps({"first":rows[0],"last":rows[-1],"eval":ev},indent=2))
PY

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE TA-OPD; weights deleted"
