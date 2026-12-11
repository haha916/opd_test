#!/bin/bash
# EOPD checkpoint was trained; its original 0.6 eval was aborted before any
# benchmark output.  Re-run the full eval at T=1.0, then write result.json
# and delete the weights.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
ROOT=$REPO/outputs/eopd_lr3e6_20261118
CKPT=$ROOT/train/step_0200
E=$ROOT/eval
L=$REPO/outputs/logs/eopd_lr3e6_20261118
mkdir -p "$E" "$L"

[ -d "$CKPT" ] || { echo "checkpoint missing: $CKPT"; exit 2; }
echo "[$(date '+%H:%M:%S')] full eval EOPD at T=1.0"
bash "$REPO/scripts/eval/eval_ckpt_full.sh" \
  --model-path "$CKPT" \
  --tag eopd_lr3e6_200_T1p1 \
  --out-dir "$E" > "$L/eval_full_T1.log" 2>&1
rc=$?
echo "[$(date '+%H:%M:%S')] full eval rc=$rc"
if [ "$rc" -ne 0 ] || [ ! -f "$E/all_summary.json" ] || [ ! -f "$E/holdout_kl.json" ]; then
  echo "[$(date '+%H:%M:%S')] ERROR: eval failed; keeping weights"
  tail -60 "$L/eval_full_T1.log"
  exit 1
fi

"$PY" - "$ROOT/train/metrics.jsonl" "$E/all_summary.json" "$E/holdout_kl.json" "$ROOT/result.json" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
ev=json.load(open(sys.argv[2])); ho=json.load(open(sys.argv[3]))
out={"first":rows[0],"last":rows[-1],"eval":ev,"holdout":ho,
     "eval_temperature":1.0,"eval_top_p":1.0}
json.dump(out,open(sys.argv[4],"w"),indent=2,ensure_ascii=False)
print(json.dumps({"last":rows[-1],"eval":{"macro_acc":ev.get("macro_acc_mean"),"macro_pass":ev.get("macro_pass_n")},
                  "holdout":ho.get("models",{})},indent=2,ensure_ascii=False))
PY

rm -rf "$CKPT"
echo "[$(date '+%H:%M:%S')] DONE EOPD T=1.0; weights deleted"
