#!/bin/bash
# Evaluate the already-trained highkl T=1.0 checkpoint and keep weights.
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
ROOT=$REPO/outputs/highkl_dyn_T1p1_20261119
CKPT=$ROOT/train/step_0200
E=$ROOT/eval
L=$REPO/outputs/logs/retrain_T1p1_20261119/highkl_eval_only
mkdir -p "$E" "$L"
[ -d "$CKPT" ] || { echo "checkpoint missing"; exit 2; }

echo "[$(date +%H:%M:%S)] full eval highkl (T=1.0, top_p=1.0, top_k=-1)"
bash "$REPO/scripts/eval/eval_ckpt_full.sh" \
  --model-path "$CKPT" --tag highkl_dyn_T1p1_200 --out-dir "$E" \
  > "$L/eval_full.log" 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ] || [ ! -f "$E/holdout_kl.json" ]; then
  echo "eval failed; keeping weights"; tail -60 "$L/eval_full.log"; exit 1
fi

echo "[$(date +%H:%M:%S)] checkpoint logp highkl"
"$PY" -I "$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py" \
  --checkpoint "$CKPT" --positions-npz "$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz" \
  --flag all --out-dir "$ROOT/train/checkpoint_logp" --threads 10 > "$L/checkpoint_logp.log" 2>&1
lrc=$?
echo "[$(date +%H:%M:%S)] checkpoint logp rc=$lrc"

"$PY" - "$ROOT/train/metrics.jsonl" "$E/all_summary.json" "$E/holdout_kl.json" \
  "$ROOT/train/checkpoint_logp/checkpoint_logp.npz" "$ROOT/result.json" "$CKPT" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2])); ho=json.load(open(sys.argv[3]))
out={"first":rows[0],"last":rows[-1],"eval":ev,"holdout":ho,
     "checkpoint_logp":sys.argv[4],"weights_kept":sys.argv[6],
     "eval_temperature":1.0,"eval_top_p":1.0,"eval_top_k":-1}
json.dump(out,open(sys.argv[5],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"eval":{"macro_acc":ev.get("macro_acc_mean"),
                  "macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY
printf '%s\n' "$CKPT" > "$ROOT/WEIGHTS_KEPT.txt"
echo "[$(date +%H:%M:%S)] DONE highkl eval; weights kept"
