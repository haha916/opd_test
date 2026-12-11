#!/bin/bash
# Re-run highkl, TIP, TA-OPD under the T=1.0 / top_p=1.0 / top_k=-1 protocol.
# highkl weights are KEPT; TIP/TA-OPD weights are deleted after their evals
# (disk is tight: highkl + existing FKL/new-arm/CE checkpoints).
#
# highkl: dynamic RKL>0.2, lr 3e-6, 200 steps.
# TIP:    Soft-OR top20%, entropy clip q98, lr 3e-6, 200 steps.
# TA-OPD: teachability top5%, top-K=16, lr 3e-6, 200 steps.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
POS=$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz
CE_ROOT=$REPO/outputs/teacher_top16_ce_allpos_20261118
WAIT=$CE_ROOT/result.json
LOGS=$REPO/outputs/logs/retrain_T1p1_20261119
mkdir -p "$LOGS"

echo "=== waiting for Teacher top-16 CE to finish ==="
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  # fallback: CE eval has an all_summary and the FKL/CE runner is gone
  if [ -f "$CE_ROOT/eval/all_summary.json" ] && ! pgrep -f "run_fkl_ce_arms_20261118.sh" >/dev/null 2>&1; then
    echo "[$(date +%H:%M:%S)] CE runner ended; proceeding without $WAIT"
    break
  fi
  now=$(date +%s)
  if [ $((now - start)) -gt 43200 ]; then
    echo "[$(date +%H:%M:%S)] timeout waiting for CE; abort"; exit 4
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] CE done (or skipped); starting retrains"
sleep 60

run_arm() {
  local name="$1" train="$2" args="$3" keep="$4"
  local root="$REPO/outputs/$name"
  local out="$root/train" ev="$root/eval" log="$LOGS/$name"
  mkdir -p "$out" "$ev" "$log"

  if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    echo "[$(date +%H:%M:%S)] no GPU; abort $name"; return 3
  fi
  local avail
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] only ${avail}G free; abort $name"; return 2
  fi

  echo "[$(date +%H:%M:%S)] smoke $name"
  rm -rf "$out/_smoke"
  "$PY" "$train" $args --steps 1 --lr 3e-6 --no-save-final \
    --out-dir "$out/_smoke" > "$log/smoke.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$out/_smoke/config.json" ]; then
    echo "[$(date +%H:%M:%S)] SMOKE FAILED $name rc=$rc"
    tail -40 "$log/smoke.log"
    return 1
  fi
  tail -3 "$log/smoke.log"
  rm -rf "$out/_smoke"

  echo "[$(date +%H:%M:%S)] START $name (avail=${avail}G)"
  "$PY" "$train" $args --steps 200 --lr 3e-6 --out-dir "$out" > "$log/train.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$out/config.json" ] || [ ! -d "$out/step_0200" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: training failed $name"
    tail -40 "$log/train.log"
    return 1
  fi

  echo "[$(date +%H:%M:%S)] full eval $name (T=1.0, top_p=1.0, top_k=-1)"
  bash "$FULL_EVAL" \
    --model-path "$out/step_0200" \
    --tag "${name}_T1p1" \
    --out-dir "$ev" > "$log/eval_full.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] full eval rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$ev/all_summary.json" ] || [ ! -f "$ev/holdout_kl.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: full eval failed $name; keeping weights"
    tail -60 "$log/eval_full.log"
    return 1
  fi

  echo "[$(date +%H:%M:%S)] checkpoint logp $name"
  "$PY" -I "$REC" --checkpoint "$out/step_0200" \
    --positions-npz "$POS" --flag all \
    --out-dir "$out/checkpoint_logp" --threads 10 > "$log/checkpoint_logp.log" 2>&1
  local lrc=$?
  echo "[$(date +%H:%M:%S)] checkpoint logp rc=$lrc $name"

  "$PY" - "$out/metrics.jsonl" "$ev/all_summary.json" "$ev/holdout_kl.json" \
    "$out/checkpoint_logp/checkpoint_logp.npz" "$root/result.json" "$out/step_0200" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2])); ho=json.load(open(sys.argv[3]))
out={"first":rows[0],"last":rows[-1],"eval":ev,"holdout":ho,
     "checkpoint_logp":sys.argv[4],"weights_path":sys.argv[6],
     "eval_temperature":1.0,"eval_top_p":1.0,"eval_top_k":-1}
json.dump(out,open(sys.argv[5],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"last":rows[-1],"eval":{"macro_acc":ev.get("macro_acc_mean"),
                  "macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY

  if [ "$keep" = "1" ]; then
    printf '%s\n' "$out/step_0200" > "$root/WEIGHTS_KEPT.txt"
    echo "[$(date +%H:%M:%S)] DONE $name; weights KEPT"
  else
    rm -rf "$out/step_0200"
    printf '%s\n' "$out/step_0200" > "$root/WEIGHTS_DELETED.txt"
    echo "[$(date +%H:%M:%S)] DONE $name; weights deleted"
  fi
  return 0
}

run_arm highkl_dyn_T1p1_20261119 \
  "$REPO/scripts/analysis/train_fixed_pool_dynamic_rkl.py" \
  "--rkl-threshold 0.2" 1

run_arm tip_T1p1_20261119 \
  "$REPO/scripts/analysis/train_fixed_pool_dynamic_tip.py" \
  "--top-frac 0.20 --ent-clip-quantile 0.98" 0

run_arm taopd_T1p1_20261119 \
  "$REPO/scripts/analysis/train_fixed_pool_dynamic_taopd.py" \
  "--top-frac 0.05 --topk 16" 0

echo "[$(date +%H:%M:%S)] ALL RETRAINS DONE"
