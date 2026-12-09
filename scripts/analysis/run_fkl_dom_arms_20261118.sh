#!/bin/bash
# Three fixed-step1-position RKL arms, each 4,485 positions, lr 3e-6, 200 steps:
#   1) FKL-dom(2x):  FKL>=0.1 & FKL>2*RKL, random 4,485 of 6,965
#   2) both-high:    RKL>=0.1 & FKL>=0.1 & neither ratio>2, random 4,485 of 11,446
#   3) RKL-dom(2x):  RKL>=0.1 & RKL>2*FKL, random 4,485 of 5,575
#
# Fixed masks from outputs/fkl_dom_arms_20261118/arm_masks_4485.npz.
# Each arm: 1-step smoke -> 200-step train -> benchmark + held-out KL -> delete weights.
# Queue: after EOPD eval.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
FULL_EVAL=$REPO/scripts/eval/eval_ckpt_full.sh
MASKS=$REPO/outputs/fkl_dom_arms_20261118/arm_masks_4485.npz
ROOT=$REPO/outputs/fkl_dom_arms_20261118
LOGS=$REPO/outputs/logs/fkl_dom_arms_20261118
WAIT=$REPO/outputs/eopd_lr3e6_20261118/eval/all_summary.json
PREV_TASK=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/3d2dd3d6-3645-41e2-8a46-171eb41740c3/tasks/bvwwpwx33.output
mkdir -p "$LOGS" "$ROOT"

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
echo "[$(date +%H:%M:%S)] EOPD done (or skipped); starting FKL-dom arms"
sleep 60

run_arm() {
  local name="$1"
  local flag="$2"
  local out="$ROOT/$name/train"
  local ev="$ROOT/$name/eval"
  local log="$LOGS/$name"
  mkdir -p "$out" "$ev" "$log"

  if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
    echo "[$(date +%H:%M:%S)] no GPU; abort $name"
    return 3
  fi
  local avail
  avail=$(df -BG /root/autodl-tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] only ${avail}G free; abort $name"
    return 2
  fi

  echo "[$(date +%H:%M:%S)] smoke $name"
  rm -rf "$out/_smoke"
  "$PY" "$TRAIN" --positions-npz "$MASKS" --flag "$flag" --loss rkl \
    --steps 1 --lr 3e-6 --out-dir "$out/_smoke" > "$log/smoke.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] || [ ! -f "$out/_smoke/config.json" ] || [ ! -d "$out/_smoke/step_0001" ]; then
    echo "[$(date +%H:%M:%S)] SMOKE FAILED $name rc=$rc"
    tail -40 "$log/smoke.log"
    return 1
  fi
  local nsel
  nsel=$(python - "$out/_smoke/config.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))
print(c.get("n_selected", c.get("n_positions_selected", "?")))
PY
)
  echo "[$(date +%H:%M:%S)] smoke ok $name n_selected=$nsel"
  rm -rf "$out/_smoke"

  echo "[$(date +%H:%M:%S)] START $name (avail=${avail}G)"
  "$PY" "$TRAIN" --positions-npz "$MASKS" --flag "$flag" --loss rkl \
    --steps 200 --lr 3e-6 --out-dir "$out" > "$log/train.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] train rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$out/config.json" ] || [ ! -d "$out/step_0200" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: training failed $name"
    tail -40 "$log/train.log"
    return 1
  fi

  echo "[$(date +%H:%M:%S)] full eval $name (benchmark + held-out KL)"
  bash "$FULL_EVAL" \
    --model-path "$out/step_0200" \
    --tag "${name}_lr3e6_200" \
    --out-dir "$ev" > "$log/eval_full.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] eval rc=$rc $name"
  if [ "$rc" -ne 0 ] || [ ! -f "$ev/all_summary.json" ] || [ ! -f "$ev/holdout_kl.json" ]; then
    echo "[$(date +%H:%M:%S)] ERROR: full eval failed $name; keeping weights"
    tail -60 "$log/eval_full.log"
    return 1
  fi

  "$PY" - "$out/metrics.jsonl" "$ev/all_summary.json" "$ev/holdout_kl.json" "$ROOT/$name/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2])); ho=json.load(open(sys.argv[3]))
out={"first":rows[0],"last":rows[-1],"eval":ev,"holdout":ho}
json.dump(out,open(sys.argv[4],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"last":rows[-1],"eval":{"macro_acc":ev.get("macro_acc_mean"),"macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY

  rm -rf "$out/step_0200"
  echo "[$(date +%H:%M:%S)] DONE $name; weights deleted"
  return 0
}

run_arm fkldom2_4485 fkldom2_4485
run_arm bothhigh_4485 bothhigh_4485
run_arm rkldom2_4485 rkldom2_4485

echo "[$(date +%H:%M:%S)] ALL FKL-DOM ARMS DONE"
