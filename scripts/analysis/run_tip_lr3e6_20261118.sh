#!/bin/bash
# TIP (arXiv 2604.14084) Soft-OR dynamic selection, lr 3e-6, 200 steps.
#
# Each step: student entropy h_t, per-token reverse KL delta_t;
# clip h at batch q98, min-max normalize both; score = h + delta - h*delta;
# keep top 20% by Soft-OR (TIP paper's Soft-OR budget), train RKL only there.
# Mask recomputed each step.  Same protocol/eval as the other arms.
#
# Queue: after TA-OPD.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_tip.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
OUT=$REPO/outputs/tip_lr3e6_20261118/train
E=$REPO/outputs/tip_lr3e6_20261118/eval
L=$REPO/outputs/logs/tip_lr3e6_20261118
WAIT=$REPO/outputs/taopd_lr3e6_20261118/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bpd8opxxc.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for TA-OPD eval ==="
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
echo "[$(date +%H:%M:%S)] previous eval done (or skipped); starting TIP"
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

echo "[$(date +%H:%M:%S)] smoke: TIP Soft-OR"
rm -rf "$OUT/_smoke"
"$PY" "$S" --steps 1 --lr 3e-6 --top-frac 0.20 --ent-clip-quantile 0.98 \
  --out-dir "$OUT/_smoke" > "$L/smoke_tip.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/step_0001/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke_tip.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

echo "[$(date +%H:%M:%S)] START TIP (avail=${avail}G)"
"$PY" "$S" --steps 200 --lr 3e-6 --top-frac 0.20 --ent-clip-quantile 0.98 \
  --out-dir "$OUT" > "$L/train_tip.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_tip.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag tip_lr3e6_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval_tip.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval_tip.log"
  exit 1
fi

"$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$REPO/outputs/tip_lr3e6_20261118/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2]))
json.dump({"first":rows[0],"last":rows[-1],"eval":ev},open(sys.argv[3],"w"),indent=2)
print(json.dumps({"first":rows[0],"last":rows[-1],"eval":ev},indent=2))
PY

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE TIP; weights deleted"
