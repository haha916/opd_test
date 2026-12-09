#!/bin/bash
# 200-step rerun of the selective-FKL policy, this time saving the final
# checkpoint and evaluating it.
#
# Policy: dynamic FKL only on the 2,073 "FKL-effective" positions selected
# from the 2026-11-12 500-step runs; static RKL everywhere else.
# Mask: outputs/long_run_20261115/static_rkl_dynamic_fkl/fkl_effective_positions.npz
#   (2,073 positions = 2.39%, 2,024 partial + 49 disjoint; 84,730 static RKL)
#
# Same training setup as the 500-step diagnostic run: lr 1e-6, wd 0.01,
# bs 64, seed 0, chunk 128, segment 2048, topk 60, p_threshold 0.01,
# union record every 8 steps; now 200 steps, final checkpoint saved, then
# evaluated on aime24/aime25/amc23 (n=4, 32k, non-thinking, base tokenizer).
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_long_horizon_kl.py
MASK=$REPO/outputs/long_run_20261115/static_rkl_dynamic_fkl/fkl_effective_positions.npz
OUT=$REPO/outputs/static_rkl_dynamic_fkl_200_20261116
L=$REPO/outputs/logs/static_rkl_dynamic_fkl_200_20261116
BASE_MODEL=/root/autodl-tmp/models/models/Qwen3-1.7B
FLAG=fkl_effective

mkdir -p "$OUT" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

if [ ! -f "$MASK" ]; then
  echo "[$(date +%H:%M:%S)] mask missing: $MASK"
  exit 1
fi
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] START 200-step static-RKL dynamic-FKL (avail=${avail}G)"
"$PY" "$S" --mode dynamic_fkl \
  --dynamic-allowed-npz "$MASK" --dynamic-allowed-flag "$FLAG" \
  --max-steps 200 --min-steps 200 \
  --plateau-window 25 --plateau-threshold 0.01 --patience 1000 \
  --save-final \
  --out-dir "$OUT" > "$L/train.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/step_0200/config.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train.log"
  exit 1
fi

"$PY" -I "$REPO/scripts/eval/eval_ckpt_bench.py" \
  --model-path "$OUT/step_0200" \
  --tokenizer-path "$BASE_MODEL" \
  --tag "${FLAG}_200" \
  --benchmarks aime24 aime25 amc23 \
  --out-dir "$OUT/eval/$FLAG" \
  --n 4 --max-tokens 32768 --max-model-len 34000 \
  --gpu-memory-utilization 0.9 --max-num-seqs 12 \
  --no-enable-thinking > "$L/eval.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/eval/$FLAG/all_summary.json" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: eval failed"
  tail -40 "$L/eval.log"
  exit 1
fi
echo "[$(date +%H:%M:%S)] DONE"
