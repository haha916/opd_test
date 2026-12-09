#!/usr/bin/env bash
# Build a problem-disjoint held-out pool (eval-benchmark problems) and evaluate
# RKL/FKL/JSD on it for the surviving bal_quad_20261128 fixed-trajectory arms.
#
# Usage:
#   bash scripts/analysis/run_heldout_bench_eval_20261209.sh          # all 8 arms
#   ARMS="hl_rkl hl_fkl" bash scripts/analysis/run_heldout_bench_eval_20261209.sh
#   BATCH=4 bash ...   # students per eval run (base + BATCH arms + teacher)
set -euo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
ARMS_DIR=${ARMS_DIR:-$REPO/outputs/bal_quad_20261128}
OUT=${OUT:-$REPO/outputs/heldout_bench_20261209}
LOG=${LOG:-$REPO/outputs/logs/heldout_bench_20261209}
BATCH=${BATCH:-2}
ARMS=${ARMS:-"hh_rkl hh_fkl hl_rkl hl_fkl lh_rkl lh_fkl ll_rkl ll_fkl"}
STAGE_ONLY=${STAGE_ONLY:-0}

mkdir -p "$OUT/eval" "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "=== stage 1: build held-out pool (queries -> rollouts -> teacher logp -> select)"
$PY -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" --stage all \
  > "$LOG/build_pool.log" 2>&1
tail -3 "$LOG/build_pool.log"

if [ "$STAGE_ONLY" = "1" ]; then
  log "STAGE_ONLY=1, stop after pool build"
  exit 0
fi

SELECTED=$(ls "$OUT"/heldout_selected_*.json | head -1)
log "=== stage 2: RKL/FKL eval, heldout=$SELECTED"

eval_group() {
  local names=("$@")
  local specs=()
  specs+=("base=$BASE")
  for n in "${names[@]}"; do
    specs+=("$n=$ARMS_DIR/$n/train/step_0200")
  done
  local tag
  tag=$(IFS=_; echo "${names[*]}")
  log "--- eval group: ${names[*]}"
  $PY -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$OUT/teacher_logp.jsonl" \
    --selected "$SELECTED" \
    --models "${specs[@]}" \
    --teacher-path /root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
    --base-name base --device cuda \
    --out "$OUT/eval/group_${tag}.json" \
    > "$LOG/eval_${tag}.log" 2>&1
  grep -E '"rkl_reduction"|"fkl_reduction"' "$OUT/eval/group_${tag}.json" | head -6 || true
}

# batch arms into groups of $BATCH
group=()
for arm in $ARMS; do
  group+=("$arm")
  if [ "${#group[@]}" -eq "$BATCH" ]; then
    eval_group "${group[@]}"
    group=()
  fi
done
if [ "${#group[@]}" -gt 0 ]; then
  eval_group "${group[@]}"
fi

log "=== stage 3: summary"
$PY -I - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
rows = {}
for f in sorted((out / "eval").glob("group_*.json")):
    d = json.loads(f.read_text())["models"]
    for name, rec in d.items():
        rows.setdefault(name, rec)

print(f"{'model':10s} {'rkl':>8s} {'d_rkl%':>8s} {'fkl':>8s} {'d_fkl%':>8s} "
      f"{'jsd':>8s} {'d_jsd%':>8s}")
base = rows.get("base", {})
for name, r in rows.items():
    print(f"{name:10s} {r['rkl']:8.4f} {100*r.get('rkl_reduction',0):8.2f} "
          f"{r['fkl']:8.4f} {100*r.get('fkl_reduction',0):8.2f} "
          f"{r['jsd']:8.4f} {100*r.get('jsd_reduction',0):8.2f}")
meta = json.loads((Path(sys.argv[1]) / "eval" / sorted(
    (out / "eval").glob("group_*.json"))[0].name).read_text())["heldout"]
print(f"\nheldout: {meta['n_traj']} trajs / {meta['n_positions']} positions "
      f"(eval-benchmark problems, disjoint from training)")
PYEOF
touch "$OUT/DONE"
log "DONE -> $OUT/DONE"
