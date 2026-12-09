#!/bin/bash
# Downstream generation accuracy for the KL baselines and the round-2 rule.
#
# Models: base, reverse, double_fkl, lh_rule, lh_rule_rev.
# Benchmarks: aime24 aime25 amc23 (new prompts for the student; the 16 diverse
# training queries are not used here).  Project-standard sampling:
# n=8, temperature=1.0, top_p=1.0, max_tokens=12288, thinking disabled.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DEFAULT=$(cd "$SCRIPT_DIR/../.." && pwd)
REPO=${REPO:-$REPO_DEFAULT}
PY=${PY:-python}
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}

ROOT=${ROOT:-$REPO/outputs/mixed_loss_3arm_20261202}
OUT=${OUT:-$REPO/outputs/downstream_eval_20261203}
LOG=${LOG:-$REPO/outputs/logs/downstream_eval_20261203}
EVAL=$REPO/scripts/eval/eval_ckpt_bench.py
DATA_DIR=${DATA_DIR:-/root/autodl-tmp/models/datasets/eval_processed/boxed}
BENCHMARKS=${BENCHMARKS:-"aime24 aime25 amc23"}
N=${N:-8}
MAX_TOKENS=${MAX_TOKENS:-12288}

mkdir -p "$OUT" "$LOG"
log() { echo "[$(date '+%F %T')] $*"; }

ARMS=(
  "base=$BASE"
  "reverse=$ROOT/reverse/train/step_0200"
  "double_fkl=$ROOT/double_fkl/train/step_0200"
  "lh_rule=$ROOT/lh_rule/train/step_0200"
  "lh_rule_rev=$ROOT/lh_rule_rev/train/step_0200"
)

log "DOWNSTREAM EVAL benchmarks=$BENCHMARKS n=$N max_tokens=$MAX_TOKENS"
for spec in "${ARMS[@]}"; do
  arm=${spec%%=*}
  model=${spec#*=}
  out=$OUT/$arm
  if [ -s "$out/all_summary.json" ]; then
    log "SKIP $arm (exists)"
    continue
  fi
  if [ ! -e "$model/config.json" ]; then
    log "MISSING model $arm: $model"
    exit 2
  fi
  log "EVAL $arm: $model"
  "$PY" -I "$EVAL" \
    --model-path "$model" --tokenizer-path "$BASE" --tag "$arm" \
    --benchmarks $BENCHMARKS --data-dir "$DATA_DIR" \
    --n "$N" --max-tokens "$MAX_TOKENS" \
    --temperature 1.0 --top-p 1.0 \
    --out-dir "$out" > "$LOG/${arm}.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] || [ ! -s "$out/all_summary.json" ]; then
    log "EVAL FAILED $arm rc=$rc"; tail -40 "$LOG/${arm}.log"; exit 4
  fi
  log "DONE $arm"
done

log "AGGREGATE downstream results"
"$PY" -I - <<PYEOF
import json
from pathlib import Path
arms = ["base", "reverse", "double_fkl", "lh_rule", "lh_rule_rev"]
out = Path("$OUT")
rows = []
for a in arms:
    p = out / a / "all_summary.json"
    if not p.exists():
        continue
    d = json.load(open(p))
    row = {"arm": a, "macro_acc": d["macro_acc_mean"],
           "macro_pass_n": d["macro_pass_n"]}
    for b, m in d["per_bench"].items():
        row[b + "_acc"] = m["acc_mean"]
        row[b + "_pass_n"] = m["pass_n"]
    rows.append(row)
import csv
if rows:
    keys = list(rows[0].keys())
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)
    benches = sorted({k[:-4] for r in rows for k in r if k.endswith('_acc')})
    lines = ["| arm | macro acc@n | macro pass@n | " + " | ".join(f"{b} acc" for b in benches) + " |",
             "|---|---:|---:|" + "---:|" * len(benches)]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['macro_acc']:.4f} | {r['macro_pass_n']:.4f} | "
                     + " | ".join(f"{r[b+'_acc']:.4f}" for b in benches) + " |")
    (out / "SUMMARY_zh.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
PYEOF

touch "$OUT/DOWNSTREAM_DONE"
log "DOWNSTREAM DONE: $OUT/DOWNSTREAM_DONE"
