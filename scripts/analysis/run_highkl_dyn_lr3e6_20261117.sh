#!/bin/bash
# Dynamic high-KL arm: at every step select positions with current full-vocab
# RKL > 0.2, train RKL only there (mask recomputed each step), lr 3e-6.
#
# Contrast:
#   - four shape arms (shape_arms_20261116): FIXED step1 masks, lr 1e-6
#   - entropy_dyn/gt (entropy_arms_200_20261114): dynamic entropy masks, lr 1e-6
#   - this arm: dynamic RKL>0.2 mask, lr 3e-6
#
# Queue: waits for the entropy lr=3e-6 eval to finish.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_rkl.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
R=$REPO/outputs/highkl_dyn_lr3e6_20261117
L=$REPO/outputs/logs/highkl_dyn_lr3e6_20261117
OUT=$R/train
E=$R/eval
WAIT=$REPO/outputs/entropy_dyn_lr3e6_20261117/eval/all_summary.json
ENT_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/b6cgzzvke.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for entropy lr=3e-6 eval ==="
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ -f "$ENT_TASK" ] && grep -qE "ERROR|DONE|timeout waiting" "$ENT_TASK"; then
    echo "[$(date +%H:%M:%S)] entropy run ended without $WAIT; proceeding"
    break
  fi
  now=$(date +%s)
  if [ $((now - start)) -gt 43200 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] entropy eval done (or skipped); starting dynamic high-KL lr3e-6"
sleep 60

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 6 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

# ---- smoke: 2 steps, dynamic RKL>0.2 ----
echo "[$(date +%H:%M:%S)] smoke: dynamic RKL>0.2"
"$PY" "$S" --steps 2 --lr 3e-6 --rkl-threshold 0.2 \
  --out-dir "$R/smoke" > "$L/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$R/smoke/step_0002/config.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke.log"
  exit 1
fi
echo "[$(date +%H:%M:%S)] smoke OK"
rm -rf "$R/smoke"

# ---- real run: 200 steps ----
echo "[$(date +%H:%M:%S)] START highkl_dyn lr=3e-6 (avail=${avail}G)"
"$PY" "$S" --steps 200 --lr 3e-6 --rkl-threshold 0.2 \
  --out-dir "$OUT" > "$L/train.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train.log"
  exit 1
fi

# ---- eval ----
"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag highkl_dyn_lr3e6_200 \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$E" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed; keeping weights"
  tail -40 "$L/eval.log"
  exit 1
fi

"$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$R/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2]))
out={"first":rows[0],"last":rows[-1],"eval":ev}
json.dump(out, open(sys.argv[3],"w"), indent=2)
print(json.dumps(out, indent=2))
PY

rm -rf "$OUT/step_0200"
echo "[$(date +%H:%M:%S)] DONE highkl_dyn; weights deleted"
