#!/bin/bash
# Two all-position arms, lr 3e-6, 200 steps, weights kept:
#   1) full-vocab FKL
#   2) Teacher top-16 soft CE:
#      L = - sum_{v in Top16(p_T)} p_T(v) log p_S(v)
#      (teacher probabilities renormalized over the top-16 set)
#
# Full eval at T=1.0, top_p=1.0 (top_k=-1), plus held-out RKL/FKL and
# checkpoint logp on the training pool.  Weights are kept.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
REC=$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py
POS=$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz
LOGS=$REPO/outputs/logs/fkl_ce_20261118
mkdir -p "$LOGS"

run_arm() {
  local name="$1" loss="$2" extra="$3"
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
  "$PY" "$TRAIN" --all-positions --loss "$loss" $extra \
    --steps 1 --lr 3e-6 --out-dir "$out/_smoke" > "$log/smoke.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$out/_smoke/config.json" ] || [ ! -d "$out/_smoke/step_0001" ]; then
    echo "[$(date +%H:%M:%S)] SMOKE FAILED $name rc=$rc"
    tail -40 "$log/smoke.log"
    return 1
  fi
  "$PY" - "$out/_smoke/config.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))
print({k:c.get(k) for k in ["loss","n_selected","lr","steps","ce_topk"]})
PY
  rm -rf "$out/_smoke"

  echo "[$(date +%H:%M:%S)] START $name (avail=${avail}G)"
  "$PY" "$TRAIN" --all-positions --loss "$loss" $extra \
    --steps 200 --lr 3e-6 --out-dir "$out" > "$log/train.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$out/config.json" ] || [ ! -d "$out/step_0200" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: training failed $name"
    tail -40 "$log/train.log"
    return 1
  fi

  echo "[$(date +%H:%M:%S)] full eval $name (T=1.0, top_p=1.0)"
  bash "$FULL_EVAL" \
    --model-path "$out/step_0200" \
    --tag "$name" \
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
     "checkpoint_logp":sys.argv[4],"weights_kept":sys.argv[6],
     "eval_temperature":1.0,"eval_top_p":1.0}
json.dump(out,open(sys.argv[5],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"last":rows[-1],"eval":{"macro_acc":ev.get("macro_acc_mean"),
                  "macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY
  printf '%s\n' "$out/step_0200" > "$root/WEIGHTS_KEPT.txt"
  echo "[$(date +%H:%M:%S)] DONE $name; weights KEPT"
  return 0
}

run_arm fkl_allpos_20261118 fkl ""
run_arm teacher_top16_ce_allpos_20261118 teacher_topk_ce "--ce-topk 16"
echo "[$(date +%H:%M:%S)] ALL FKL/CE ARMS DONE"
