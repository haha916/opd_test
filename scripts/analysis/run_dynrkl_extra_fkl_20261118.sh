#!/bin/bash
# New arm: dynamic RKL>0.2 selection, every selected position uses RKL;
# additionally use FKL if any teacher token p_T>5% has student p_S<5%.
#
# lr 3e-6, 200 steps, fixed 64 trajectories.  Full eval = benchmark +
# held-out RKL/FKL, plus checkpoint logp on the training pool for
# position-level probability-change analysis.  Queue: after EOPD; then
# hand off to the three fixed-position arms.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_dynamic_rkl.py
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
POS=$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz
ROOT=$REPO/outputs/dynrkl02_extra_fkl5_20261118
OUT=$ROOT/train
E=$ROOT/eval
L=$REPO/outputs/logs/dynrkl02_extra_fkl5_20261118
WAIT=$REPO/outputs/eopd_lr3e6_20261118/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bvwwpwx33.output
mkdir -p "$OUT" "$E" "$L"

echo "=== waiting for EOPD eval ==="
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  if [ -f "$PREV_TASK" ] && grep -qE "ERROR|DONE|timeout waiting" "$PREV_TASK"; then
    echo "[$(date +%H:%M:%S)] EOPD task ended without $WAIT; proceeding"
    break
  fi
  now=$(date +%s)
  if [ $((now - start)) -gt 86400 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for EOPD; abort"
    exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] EOPD done (or skipped); starting new arm"
sleep 60

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date +%H:%M:%S)] no GPU; abort"
  exit 3
fi
avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "${avail:-0}" -lt 5 ]; then
  echo "[$(date +%H:%M:%S)] only ${avail}G free; abort"
  exit 2
fi

ARGS=(--rkl-threshold 0.2 --extra-fkl-uncovered
      --fkl-uncovered-threshold 0.05 --fkl-alpha 1.0)

echo "[$(date +%H:%M:%S)] smoke: dynamic RKL>0.2 + extra FKL(5%)"
rm -rf "$OUT/_smoke"
"$PY" "$TRAIN" "${ARGS[@]}" --steps 1 --lr 3e-6 \
  --out-dir "$OUT/_smoke" > "$L/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/_smoke/config.json" ] || [ ! -d "$OUT/_smoke/step_0001" ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED rc=$rc"
  tail -40 "$L/smoke.log"
  exit 1
fi
"$PY" - "$OUT/_smoke/metrics.jsonl" <<'PY'
import json,sys
r=json.loads(open(sys.argv[1]).readline())
print({k:r.get(k) for k in ["step","n_positions_selected","selected_frac","mean_rkl_selected",
                            "mean_fkl_selected","n_extra_fkl_selected","frac_extra_fkl_selected"]})
PY
rm -rf "$OUT/_smoke"

echo "[$(date +%H:%M:%S)] START dynamic RKL>0.2 + extra FKL(5%) (avail=${avail}G)"
"$PY" "$TRAIN" "${ARGS[@]}" --steps 200 --lr 3e-6 \
  --out-dir "$OUT" > "$L/train.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] train rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/config.json" ] || [ ! -d "$OUT/step_0200" ]; then
  echo "[$(date +%H:%M:%S)] ERROR: training failed"
  tail -40 "$L/train.log"
else
  echo "[$(date +%H:%M:%S)] full eval (benchmark + held-out KL)"
  bash "$FULL_EVAL" \
    --model-path "$OUT/step_0200" \
    --tag dynrkl02_extra_fkl5_200 \
    --out-dir "$E" > "$L/eval_full.log" 2>&1
  erc=$?
  echo "[$(date +%H:%M:%S)] full eval rc=$erc"
  if [ "$erc" -ne 0 ] || [ ! -f "$E/all_summary.json" ] || [ ! -f "$E/holdout_kl.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: full eval failed; keeping weights"
    tail -60 "$L/eval_full.log"
  else
    echo "[$(date +%H:%M:%S)] checkpoint logp on training pool"
    "$PY" -I "$REC" --checkpoint "$OUT/step_0200" \
      --positions-npz "$POS" --flag all \
      --out-dir "$OUT/checkpoint_logp" --threads 10 > "$L/checkpoint_logp.log" 2>&1
    lrc=$?
    echo "[$(date +%H:%M:%S)] checkpoint logp rc=$lrc"
    if [ "$lrc" -eq 0 ] && [ -f "$OUT/checkpoint_logp/checkpoint_logp.npz" ]; then
      "$PY" - "$OUT/metrics.jsonl" "$E/all_summary.json" "$E/holdout_kl.json" \
        "$OUT/checkpoint_logp/checkpoint_logp.npz" "$ROOT/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2])); ho=json.load(open(sys.argv[3]))
out={"first":rows[0],"last":rows[-1],"eval":ev,"holdout":ho,
     "checkpoint_logp":sys.argv[4],
     "weights_kept":str(__import__("pathlib").Path(sys.argv[4]).parents[1] / "step_0200")}
json.dump(out,open(sys.argv[5],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"last":rows[-1],"eval":{"macro_acc":ev.get("macro_acc_mean"),"macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY
      printf '%s\n' "$OUT/step_0200" > "$ROOT/WEIGHTS_KEPT.txt"
      echo "[$(date +%H:%M:%S)] DONE new arm; weights KEPT at $OUT/step_0200"
    else
      echo "[$(date +%H:%M:%S)] checkpoint logp failed; keeping weights at $OUT/step_0200"
      printf '%s\n' "$OUT/step_0200" > "$ROOT/WEIGHTS_KEPT.txt"
    fi
  fi
fi

echo "[$(date +%H:%M:%S)] handing off to FKL / Teacher top-16 CE arms"
bash "$REPO/scripts/analysis/run_fkl_ce_arms_20261118.sh" >> "$L/fkl_ce_arms.log" 2>&1
echo "[$(date +%H:%M:%S)] FKL/CE queue returned rc=$?"
