#!/bin/bash
# Dynamic entropy arm (H_S < H_T), lr 3e-6, rolling checkpoints.
#
# Protocol:
#   - fixed 64 trajectories, RKL only at positions with H_S < H_T (margin 0),
#     mask recomputed from the current student every step;
#   - lr 3e-6, wd 0.01, bs 64, grad clip 1.0, seed 0 (everything else as
#     entropy_dyn_200 in outputs/entropy_arms_200_20261114);
#   - save a checkpoint every 10 steps, delete the previous one (keep one);
#   - stop when selected positions / all positions < 5% (4,340 / 86,803);
#   - evaluate the final checkpoint on aime24/aime25/amc23, n=4, 32k,
#     non-thinking, base tokenizer.
#
# Queue: waits for the balanced RKL/FKL 200-step eval to finish.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_dynamic_entropy.py
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
R=$REPO/outputs/entropy_dyn_lr3e6_20261117
L=$REPO/outputs/logs/entropy_dyn_lr3e6_20261117
OUT=$R/train
E=$R/eval
WAIT=$REPO/outputs/balanced_rkl_fkl_20261117/eval/all_summary.json
BAL_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bxh1lfh1j.output

mkdir -p "$OUT" "$E" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== waiting for balanced RKL/FKL eval ==="
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ -f "$BAL_TASK" ] && grep -qE "ERROR|DONE balanced|timeout waiting" "$BAL_TASK"; then
    echo "[$(date +%H:%M:%S)] balanced did not produce $WAIT; proceeding anyway"
    break
  fi
  now=$(date +%s)
  if [ $((now - start)) -gt 43200 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $WAIT; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] balanced eval done (or skipped); starting entropy lr3e-6"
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

# ---- smoke: 2 steps, save every step, keep only the latest ----
echo "[$(date +%H:%M:%S)] smoke: rolling checkpoint save/delete"
"$PY" "$S" --direction lt --steps 2 --lr 3e-6 \
  --save-every 1 --keep-last-only --stop-selected-frac 0 \
  --out-dir "$R/smoke" > "$L/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$R/smoke/final.json" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke.log"
  exit 1
fi
smoke_ckpt=$(cat "$R/smoke/latest_checkpoint.txt" 2>/dev/null)
if [ ! -d "$smoke_ckpt" ] || [ -d "$R/smoke/step_0001" ] || [ ! -d "$R/smoke/step_0002" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE CHECK FAILED: ckpt=$smoke_ckpt"
  ls -la "$R/smoke"
  exit 1
fi
echo "[$(date +%H:%M:%S)] smoke OK: latest=$smoke_ckpt, step_0001 deleted"
rm -rf "$R/smoke"

# ---- real run: stop when selected < 5% ----
echo "[$(date +%H:%M:%S)] START entropy_dyn lr=3e-6 (avail=${avail}G)"
"$PY" "$S" --direction lt --steps 500 --lr 3e-6 \
  --save-every 10 --keep-last-only --stop-selected-frac 0.05 \
  --out-dir "$OUT" > "$L/train.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/final.json" ] || [ ! -f "$OUT/latest_checkpoint.txt" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train.log"
  exit 1
fi
CKPT=$(cat "$OUT/latest_checkpoint.txt")
if [ ! -d "$CKPT" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: checkpoint missing: $CKPT"
  exit 1
fi
echo "[$(date +%H:%M:%S)] train final.json:"
cat "$OUT/final.json"
echo
echo "[$(date +%H:%M:%S)] final checkpoint: $CKPT"

# ---- eval ----
"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$CKPT" \
  --tokenizer-path "$BASE_MODEL" \
  --tag entropy_dyn_lr3e6_stop5 \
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

"$PY" - "$OUT/final.json" "$E/all_summary.json" "$R/result.json" <<'PY'
import json, sys
final = json.load(open(sys.argv[1]))
ev = json.load(open(sys.argv[2]))
json.dump({"train": final, "eval": ev}, open(sys.argv[3], "w"), indent=2)
print(json.dumps({"train": final, "eval": ev}, indent=2))
PY
echo "[$(date +%H:%M:%S)] DONE; weights kept at $CKPT"
