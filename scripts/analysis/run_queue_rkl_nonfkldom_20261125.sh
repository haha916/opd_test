#!/bin/bash
# Queue 2026-11-25 (after the TIDE queue):
#   full-vocab RKL on all positions EXCEPT the base FKL-dominant region
#   (FKL >= 0.1 and FKL > 3*RKL, 4,469 positions); complement = 82,334
#   positions (94.85%).  200 steps, lr 3e-6, weights kept, full eval.
#   The mask is FIXED at the base student: positions.npz is precomputed once
#   and passed via --positions-npz/--flag; it is NOT recomputed during
#   training (no dynamic re-selection).
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN_SCRIPT=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py

ROOT=$REPO/outputs/rkl_nonfkldom_20261125
TRAIN=$ROOT/train
E=$ROOT/eval
POS=$ROOT/positions.npz
ALLPOS=$REPO/outputs/common_hard_fkl_20261125/positions_all.npz
LOG=$REPO/outputs/logs/queue_rkl_nonfkldom_20261125
PREV_PID=5267
mkdir -p "$TRAIN" "$E" "$LOG"

echo "[$(date '+%H:%M:%S')] waiting for the TIDE queue (pid $PREV_PID)"
start=$(date +%s)
until [ -f "$REPO/outputs/logs/queue_20261125/QUEUE_DONE" ] \
      || ! kill -0 "$PREV_PID" 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - start)) -gt 21600 ]; then
    echo "[$(date '+%H:%M:%S')] timeout waiting for TIDE queue"; break
  fi
  sleep 60
done
echo "[$(date '+%H:%M:%S')] previous queue ended; starting RKL-nonFKLdom"

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%H:%M:%S')] no GPU; abort"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 8 ]; then
  echo "[$(date '+%H:%M:%S')] only ${avail}G free; abort"; exit 2
fi

echo "[$(date '+%H:%M:%S')] smoke: 1 step on not_fkl_dom"
rm -rf "$TRAIN/_smoke"
"$PY" -I "$TRAIN_SCRIPT" --positions-npz "$POS" --flag not_fkl_dom \
  --loss rkl --steps 1 --lr 3e-6 --no-save-final \
  --out-dir "$TRAIN/_smoke" > "$LOG/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$TRAIN/_smoke/config.json" ]; then
  echo "[$(date '+%H:%M:%S')] SMOKE FAILED rc=$rc"; tail -40 "$LOG/smoke.log"; exit 1
fi
tail -2 "$LOG/smoke.log"
rm -rf "$TRAIN/_smoke"

echo "[$(date '+%H:%M:%S')] mask is FIXED at base (not_fkl_dom from positions.npz); no dynamic re-selection"
echo "[$(date '+%H:%M:%S')] START RKL on 82,334 non-FKL-dom positions (avail=${avail}G)"
"$PY" -I "$TRAIN_SCRIPT" --positions-npz "$POS" --flag not_fkl_dom \
  --loss rkl --steps 200 --lr 3e-6 --out-dir "$TRAIN" \
  > "$LOG/train.log" 2>&1
rc=$?
echo "[$(date '+%H:%M:%S')] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$TRAIN/step_0200" ]; then
  echo "[$(date '+%H:%M:%S')] ERROR: training failed"; tail -40 "$LOG/train.log"; exit 1
fi
echo "$TRAIN/step_0200" > "$ROOT/WEIGHTS_KEPT.txt"

echo "[$(date '+%H:%M:%S')] full eval RKL-nonFKLdom (T=1.0, top_p=1.0)"
bash "$FULL_EVAL" --model-path "$TRAIN/step_0200" \
  --tag rkl_nonfkldom_200 --out-dir "$E" > "$LOG/eval_full.log" 2>&1
echo "[$(date '+%H:%M:%S')] eval rc=$?"

if [ -f "$ALLPOS" ]; then
  echo "[$(date '+%H:%M:%S')] checkpoint logp (all positions)"
  "$PY" -I "$REC" --checkpoint "$TRAIN/step_0200" \
    --positions-npz "$ALLPOS" --flag all \
    --out-dir "$TRAIN/checkpoint_logp" --threads 10 \
    > "$LOG/checkpoint_logp.log" 2>&1
  echo "[$(date '+%H:%M:%S')] logp rc=$?"
fi

"$PY" - "$TRAIN/metrics.jsonl" "$E/all_summary.json" \
  "$E/holdout_kl.json" "$TRAIN/checkpoint_logp/checkpoint_logp.npz" \
  "$ROOT/result.json" "$TRAIN/step_0200" <<'PY'
import json, sys, os
out = {}
if os.path.exists(sys.argv[1]):
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out["first"] = rows[0]; out["last"] = rows[-1]
if os.path.exists(sys.argv[2]):
    out["eval"] = json.load(open(sys.argv[2]))
if os.path.exists(sys.argv[3]):
    out["holdout"] = json.load(open(sys.argv[3]))
out["checkpoint_logp"] = sys.argv[4] if os.path.exists(sys.argv[4]) else None
out["weights_path"] = sys.argv[6]
out["eval_temperature"] = 1.0
out["eval_top_p"] = 1.0
out["eval_top_k"] = -1
json.dump(out, open(sys.argv[5], "w"), indent=2, ensure_ascii=False)
print(json.dumps({
    "last": out.get("last", {}),
    "eval": {k: out.get("eval", {}).get(k) for k in
             ("macro_acc_mean", "macro_pass_n")},
    "holdout": out.get("holdout", {}).get("models", {}),
}, indent=2, ensure_ascii=False))
PY

echo "[$(date '+%H:%M:%S')] DONE RKL-nonFKLdom; weights kept at $TRAIN/step_0200"
touch "$LOG/QUEUE_DONE"
