#!/bin/bash
# Retrain EOPD (RKL everywhere + alpha * FKL where H_T > tau) on the fixed
# pool with the original configuration, and KEEP the weights.
# EOPD is intentionally NOT re-evaluated: the prior eval is reused
# (outputs/eopd_lr3e6_20261118/eval, 54.72 / 71.67; held-out -45.7% / -50.9%).
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
S=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
ROOT=$REPO/outputs/eopd_retrain_20261125
TRAIN=$ROOT/train
LOG=$REPO/outputs/logs/eopd_retrain_20261125
PRIOR=$REPO/outputs/eopd_lr3e6_20261118
mkdir -p "$TRAIN" "$LOG"

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "no GPU"; exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 8 ]; then
  echo "only ${avail}G free"; exit 2
fi

echo "[$(date '+%H:%M:%S')] smoke EOPD (1 step)"
rm -rf "$TRAIN/_smoke"
"$PY" -I "$S" --all-positions --loss eopd --eopd-tau 0.8 --eopd-alpha 1.0 \
  --steps 1 --lr 3e-6 --no-save-final --out-dir "$TRAIN/_smoke" \
  > "$LOG/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$TRAIN/_smoke/config.json" ]; then
  echo "SMOKE FAILED rc=$rc"; tail -40 "$LOG/smoke.log"; exit 1
fi
tail -2 "$LOG/smoke.log"
rm -rf "$TRAIN/_smoke"

echo "[$(date '+%H:%M:%S')] START EOPD 200 steps (avail=${avail}G)"
"$PY" -I "$S" --all-positions --loss eopd --eopd-tau 0.8 --eopd-alpha 1.0 \
  --steps 200 --lr 3e-6 --out-dir "$TRAIN" > "$LOG/train.log" 2>&1
rc=$?
echo "[$(date '+%H:%M:%S')] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$TRAIN/step_0200" ]; then
  echo "ERROR: training failed"; tail -40 "$LOG/train.log"; exit 1
fi
echo "$TRAIN/step_0200" > "$ROOT/WEIGHTS_KEPT.txt"

"$PY" - "$TRAIN/metrics.jsonl" "$ROOT/result.json" "$TRAIN/step_0200" "$PRIOR" <<'PY'
import json, sys, os
out = {"weights_path": sys.argv[3],
       "note": "retrained 2026-11-25 with the original EOPD config "
               "(all positions, tau=0.8, alpha=1.0, 200 steps, lr 3e-6); "
               "eval not repeated, reused from outputs/eopd_lr3e6_20261118",
       "reused_eval_dir": sys.argv[4]}
if os.path.exists(sys.argv[1]):
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out["first"] = rows[0]; out["last"] = rows[-1]
ev = os.path.join(sys.argv[4], "eval/all_summary.json")
ho = os.path.join(sys.argv[4], "eval/holdout_kl.json")
if os.path.exists(ev):
    out["reused_eval"] = json.load(open(ev))
if os.path.exists(ho):
    out["reused_holdout"] = json.load(open(ho))
json.dump(out, open(sys.argv[2], "w"), indent=2, ensure_ascii=False)
print(json.dumps({
    "last": out.get("last", {}),
    "reused_eval": {k: out.get("reused_eval", {}).get(k) for k in
                    ("macro_acc_mean", "macro_pass_n")},
}, indent=2, ensure_ascii=False))
PY

echo "[$(date '+%H:%M:%S')] DONE EOPD; weights kept at $TRAIN/step_0200"
touch "$LOG/QUEUE_DONE"
