#!/bin/bash
# Queue 2026-11-25:
#   1) wait for the common-hard dynamic FKL arm to finish;
#   2) full eval (benchmark + held-out RKL/FKL) of that arm;
#   3) record its cohort logp and analyze repair;
#   4) retrain TIDE (K=16, rho=0.2, 200 steps, lr 3e-6) and KEEP the weights.
# TIDE is NOT re-evaluated: the prior run's eval is reused
# (outputs/tide_T1p1_20261119/eval).  No weights are deleted.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
ANALYZE=$REPO/scripts/analysis/analyze_common_hard_repair.py
TIDE_TRAIN=$REPO/scripts/analysis/train_fixed_pool_tide.py

CH_ROOT=$REPO/outputs/common_hard_fkl_20261125
CH_OUT=$CH_ROOT/train
CH_E=$CH_ROOT/eval
CH_POS=$CH_ROOT/positions.npz
TIDE_ROOT=$REPO/outputs/tide_T1p1_retrain_20261125
TIDE_OUT=$TIDE_ROOT/train
LOG=$REPO/outputs/logs/queue_20261125
mkdir -p "$LOG" "$CH_E" "$TIDE_OUT"

echo "[$(date '+%H:%M:%S')] queue started; waiting for common-hard arm"
start=$(date +%s)
until [ -f "$CH_OUT/final.json" ] \
      || ! pgrep -f "train_fixed_pool_dynamic_repair_fkl.py" >/dev/null 2>&1; do
  now=$(date +%s)
  if [ $((now - start)) -gt 21600 ]; then
    echo "[$(date '+%H:%M:%S')] timeout waiting for common-hard arm"; break
  fi
  sleep 30
done
echo "[$(date '+%H:%M:%S')] common-hard arm ended"

CH_CKPT=""
if [ -f "$CH_OUT/latest_checkpoint.txt" ]; then
  CH_CKPT=$(tail -1 "$CH_OUT/latest_checkpoint.txt")
fi
if [ -n "$CH_CKPT" ] && [ -d "$CH_CKPT" ]; then
  echo "[$(date '+%H:%M:%S')] common-hard checkpoint: $CH_CKPT"
  CH_STEP=$(basename "$CH_CKPT")
  echo "[$(date '+%H:%M:%S')] full eval common-hard ($CH_STEP)"
  bash "$FULL_EVAL" \
    --model-path "$CH_CKPT" \
    --tag "commonhard_fkl_dyn_${CH_STEP#step_}" \
    --out-dir "$CH_E" > "$LOG/commonhard_eval.log" 2>&1
  echo "[$(date '+%H:%M:%S')] common-hard eval rc=$?"

  echo "[$(date '+%H:%M:%S')] record common-hard cohort logp"
  "$PY" -I "$REC" --checkpoint "$CH_CKPT" \
    --positions-npz "$CH_POS" --flag both_unsat_base_target \
    --out-dir "$CH_ROOT/checkpoint_logp" --threads 10 \
    > "$LOG/commonhard_logp.log" 2>&1
  echo "[$(date '+%H:%M:%S')] common-hard logp rc=$?"

  if [ -f "$CH_ROOT/checkpoint_logp/checkpoint_logp.npz" ]; then
    echo "[$(date '+%H:%M:%S')] analyze common-hard repair"
    "$PY" -I "$ANALYZE" \
      --positions-npz "$CH_POS" --flag both_unsat_base_target \
      --records \
        base="$REPO/outputs/repair_vs_ps_20261120/base_logp/checkpoint_logp.npz" \
        fkl200="$REPO/outputs/fkl_allpos_20261118/train/checkpoint_logp/checkpoint_logp.npz" \
        t5s5200="$REPO/outputs/dynfkl_t5_s5_T1p1_20261119/train/checkpoint_logp/checkpoint_logp.npz" \
        final="$CH_ROOT/checkpoint_logp/checkpoint_logp.npz" \
      --out "$CH_ROOT/analysis" > "$LOG/commonhard_analysis.log" 2>&1
    echo "[$(date '+%H:%M:%S')] common-hard analysis rc=$?"
  fi
else
  echo "[$(date '+%H:%M:%S')] WARNING: no common-hard checkpoint; skipping its eval"
fi

avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 8 ]; then
  echo "[$(date '+%H:%M:%S')] only ${avail}G free; abort before TIDE"; exit 2
fi

echo "[$(date '+%H:%M:%S')] START TIDE 200 steps (weights kept; avail=${avail}G)"
"$PY" -I "$TIDE_TRAIN" --steps 200 --lr 3e-6 --out-dir "$TIDE_OUT" \
  > "$LOG/tide_train.log" 2>&1
rc=$?
echo "[$(date '+%H:%M:%S')] TIDE train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -d "$TIDE_OUT/step_0200" ]; then
  echo "[$(date '+%H:%M:%S')] ERROR: TIDE training failed"
  tail -40 "$LOG/tide_train.log"; exit 1
fi
echo "$TIDE_OUT/step_0200" > "$TIDE_ROOT/WEIGHTS_KEPT.txt"

# TIDE is intentionally NOT re-evaluated: reuse the prior result.
"$PY" - "$TIDE_OUT/metrics.jsonl" "$TIDE_ROOT/result.json" \
  "$TIDE_OUT/step_0200" "$REPO/outputs/tide_T1p1_20261119/eval" <<'PY'
import json, sys, os
out = {"weights_path": sys.argv[3],
       "note": "retrained 2026-11-25; eval not repeated, reused from the "
               "2026-11-19 TIDE run",
       "reused_eval_dir": sys.argv[4]}
if os.path.exists(sys.argv[1]):
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out["first"] = rows[0]; out["last"] = rows[-1]
ev = os.path.join(sys.argv[4], "all_summary.json")
ho = os.path.join(sys.argv[4], "holdout_kl.json")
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

echo "[$(date '+%H:%M:%S')] DONE queue; TIDE weights kept at $TIDE_OUT/step_0200"
touch "$LOG/QUEUE_DONE"
