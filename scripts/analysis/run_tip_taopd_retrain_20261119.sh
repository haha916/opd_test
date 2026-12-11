#!/bin/bash
# TIP and TA-OPD retrains at T=1.0/top_p=1.0, lr 3e-6, 200 steps.
# Weights deleted after eval.  Called after highkl eval in the insertion queue.
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
POS=$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz
LOGS=$REPO/outputs/logs/retrain_T1p1_20261119
mkdir -p "$LOGS"

# Inserted after highkl eval, before TIP/TA-OPD.
echo "[$(date +%H:%M:%S)] dynamic FKL t=5%, s=5% (after highkl eval; weights deleted)"
bash "$REPO/scripts/analysis/run_dynfkl_t5_s5_20261119.sh" \
  >> "$LOGS/dynfkl_t5_s5.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] dynamic FKL t=5%, s=5% rc=$rc"

echo "[$(date +%H:%M:%S)] RKL exclude-uncovered arm (after highkl eval)"
bash "$REPO/scripts/analysis/run_rkl_exclude_uncov_20261119.sh" \
  >> "$LOGS/rkl_exclude_uncov.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] RKL exclude-uncovered rc=$rc"

echo "[$(date +%H:%M:%S)] all-position RKL baseline (before TIP; weights kept)"
bash "$REPO/scripts/analysis/run_allpos_rkl_20261119.sh" \
  >> "$LOGS/allpos_rkl.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] all-position RKL rc=$rc"

run_arm() {
  local name="$1" train="$2" args="$3"
  local root="$REPO/outputs/$name"
  local out="$root/train" ev="$root/eval" log="$LOGS/$name"
  mkdir -p "$out" "$ev" "$log"
  if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then echo "no GPU"; return 3; fi
  local avail
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 5 ]; then echo "only ${avail}G free; abort $name"; return 2; fi

  echo "[$(date +%H:%M:%S)] smoke $name"
  rm -rf "$out/_smoke"
  "$PY" "$train" $args --steps 1 --lr 3e-6 --no-save-final \
    --out-dir "$out/_smoke" > "$log/smoke.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$out/_smoke/config.json" ]; then
    echo "SMOKE FAILED $name rc=$rc"; tail -40 "$log/smoke.log"; return 1
  fi
  tail -2 "$log/smoke.log"
  rm -rf "$out/_smoke"

  echo "[$(date +%H:%M:%S)] START $name (avail=${avail}G)"
  "$PY" "$train" $args --steps 200 --lr 3e-6 --out-dir "$out" > "$log/train.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$out/config.json" ] || [ ! -d "$out/step_0200" ]; then
    echo "training failed $name"; tail -40 "$log/train.log"; return 1
  fi

  echo "[$(date +%H:%M:%S)] full eval $name"
  bash "$FULL_EVAL" --model-path "$out/step_0200" \
    --tag "${name}_T1p1" --out-dir "$ev" > "$log/eval_full.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] eval rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$ev/all_summary.json" ] || [ ! -f "$ev/holdout_kl.json" ]; then
    echo "eval failed $name; keeping weights"; tail -60 "$log/eval_full.log"; return 1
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
print(json.dumps({"eval":{"macro_acc":ev.get("macro_acc_mean"),
                  "macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY
  rm -rf "$out/step_0200"
  printf '%s\n' "$out/step_0200" > "$root/WEIGHTS_DELETED.txt"
  echo "[$(date +%H:%M:%S)] DONE $name; weights deleted"
  return 0
}

run_arm tip_T1p1_20261119 \
  "$REPO/scripts/analysis/train_fixed_pool_dynamic_tip.py" \
  "--top-frac 0.20 --ent-clip-quantile 0.98"
run_arm taopd_T1p1_20261119 \
  "$REPO/scripts/analysis/train_fixed_pool_dynamic_taopd.py" \
  "--top-frac 0.05 --topk 16"
echo "[$(date +%H:%M:%S)] TIP/TA-OPD DONE"
