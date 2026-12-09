#!/bin/bash
# Hybrid policy: dynamic FKL only on positions where the previous 500-step
# runs showed FKL can improve teacher support coverage; RKL everywhere else.
#
# Mask: outputs/long_run_20261115/static_rkl_dynamic_fkl/fkl_effective_positions.npz
#   fkl_effective = non-initial-full positions where the FKL arm or the
#   dynamic-FKL arm improved the teacher>1% coverage over all-RKL by >=5pp,
#   or reduced uncovered teacher mass over all-RKL by >=0.02.
#   2,073 positions (2.39%; 2,024 partial + 49 disjoint), 84,730 always-RKL.
#
# Everything else matches outputs/long_run_20261112/dynamic_fkl:
#   500 steps (no early stop), lr 1e-6, wd 0.01, bs 64, seed 0, chunk 128,
#   segment 2048, topk 60, p_threshold 0.01, union record every 8 steps,
#   loss normalized by total response tokens.  No checkpoint is saved.
#
# Waits up to 10h for the queued large-KL hard-exclude arm to finish its eval.
set -o pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_long_horizon_kl.py
MASK=$REPO/outputs/long_run_20261115/static_rkl_dynamic_fkl/fkl_effective_positions.npz
OUT=$REPO/outputs/long_run_20261115/static_rkl_dynamic_fkl
L=$REPO/outputs/logs/long_run_20261115
HARD_EVAL=$REPO/outputs/kl_hard_largekl_20261115/eval/all_but_hard_largekl_ge03/all_summary.json
FLAG=fkl_effective

mkdir -p "$OUT" "$L"
export PYTORCH_ALLOC_CONF=expandable_segments:True

start=$(date +%s)
while [ ! -f "$HARD_EVAL" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 36000 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for $HARD_EVAL; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] previous arm eval done; starting static-RKL dynamic-FKL"
sleep 30

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU visible; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 4 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

echo "[$(date +%H:%M:%S)] smoke test (1 step, no output kept)"
"$PY" "$S" --mode dynamic_fkl \
  --dynamic-allowed-npz "$MASK" --dynamic-allowed-flag "$FLAG" \
  --max-steps 1 --min-steps 1 --patience 1000 \
  --out-dir "$OUT/_smoke" > "$L/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || ! grep -q "dynamic-allowed positions=2073" "$L/smoke.log"; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke.log"
  exit 1
fi
rm -rf "$OUT/_smoke"

echo "[$(date +%H:%M:%S)] START 500-step static-RKL dynamic-FKL (avail=${avail}G)"
"$PY" "$S" --mode dynamic_fkl \
  --dynamic-allowed-npz "$MASK" --dynamic-allowed-flag "$FLAG" \
  --max-steps 500 --min-steps 500 \
  --plateau-window 25 --plateau-threshold 0.01 --patience 1000 \
  --out-dir "$OUT" > "$L/train_static_rkl_dynamic_fkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train_static_rkl_dynamic_fkl.log"
  exit 1
fi
echo "[$(date +%H:%M:%S)] DONE static-RKL dynamic-FKL"
