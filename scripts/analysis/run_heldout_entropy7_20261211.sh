#!/usr/bin/env bash
# Prompt-disjoint held-out re-evaluation for the 7 surviving entropy-gated
# fixed-trajectory arms (20261127 batch), replacing the contaminated repl64.
#
# Three clean held-out sets (NO query overlaps training):
#   1. restdisjoint16 : 16 unseen train_rest.parquet queries (seed 0, banned
#                       against all OPD-5120 prompt keys), 4 base rollouts
#                       each = 64 trajectories;
#   2. bench-student  : aime24(30)+aime25(30)+amc23(40) questions x 4 base
#                       rollouts = 400 trajectories;
#   3. bench-pool     : 16 stratified eval-benchmark problems (dedup vs
#                       DAPO-Math-17k) x 64 base rollouts -> 4 selected/query
#                       = 64 trajectories (also used for per-position npz
#                       and the base-entropy quadrant table).
#
# Aggregated RKL/FKL/JSD on all three (positive = closer to teacher than
# base).  Protocols 1+2 only aggregate; protocol 3 additionally stores
# per-position rkl/fkl/hs for quadrant analysis.
#
# Results (new names only; old repl64 eval files are never touched):
#   outputs/heldout_entropy7_20261211/eval/*.json + positions_g*.npz
#   outputs/heldout_entropy7_20261211/holdout_disjoint_summary.md
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507
DATA=/root/autodl-tmp/models/datasets/grpo_processed

ROOT=$REPO/outputs/heldout_entropy7_20261211
EV=$ROOT/eval
LOG=$REPO/outputs/logs/heldout_entropy7_20261211
REST=$REPO/outputs/heldout_restdisjoint_entropy7_20261211
BENCH=$REPO/outputs/holdout_bench_student_entropy7_20261211
POOL=$REPO/outputs/heldout_bench_pool_entropy7_20261211

# arm name -> step_0200 checkpoint (local, 20261127 entropy-gated batch)
declare -A ARM_PATH=(
  [bb_rkl]="$REPO/outputs/highbb_full_rkl_lr3e6_20261127/train/step_0200"
  [he_rkl]="$REPO/outputs/highent1_full_rkl_lr3e6_20261127/train/step_0200"
  [he_fkl]="$REPO/outputs/fkl_full10_lr3e6_20261127/train/step_0200"
  [shl_rkl]="$REPO/outputs/stu_high_tea_low_rkl_lr3e6_20261127/train/step_0200"
  [slh_rkl]="$REPO/outputs/stu_low_tea_high_rkl_lr3e6_20261127/train/step_0200"
  [ble_rkl]="$REPO/outputs/both_low_ent_rkl_lr3e6_20261127/train/step_0200"
  [ble_fkl]="$REPO/outputs/both_low_ent_fkl_lr3e6_20261127/train/step_0200"
)
ARMS=(bb_rkl he_rkl he_fkl shl_rkl slh_rkl ble_rkl ble_fkl)
# OOM guard: teacher + base + 4 students ~= 25 GB on the 32GB card
BATCH=${BATCH:-4}
mkdir -p "$EV" "$LOG"

log() { echo "[$(date '+%F %T')] $*"; }

specs_for() {  # specs_for <out-array-name> <arm...>
  local -n dest=$1; shift
  dest=("base=$BASE")
  local a
  for a in "$@"; do dest+=("$a=${ARM_PATH[$a]}"); done
}

run_grouped() {  # run_grouped <tag> <eval-script> <extra args...> --  reads ARMS
  local tag=$1; shift
  local script=$1; shift
  local extra=("$@")
  local i=0 gi=0
  while [ $i -lt ${#ARMS[@]} ]; do
    local grp=()
    while [ $i -lt ${#ARMS[@]} ] && [ ${#grp[@]} -lt $BATCH ]; do
      grp+=("${ARMS[$i]}"); i=$((i+1))
    done
    gi=$((gi+1))
    local specs tagg
    specs_for specs "${grp[@]}"
    tagg=$(IFS=_; echo "${grp[*]}")
    local out="$EV/${tag}_g${gi}.json"
    if [ -s "$out" ]; then log "  reuse $out"; continue; fi
    "$PY" -I "$script" "${extra[@]}" --models "${specs[@]}" \
      --device cuda --chunk 64 --out "$out" \
      > "$LOG/${tag}_g${gi}.log" 2>&1
    log "  ${tag} g${gi} (${tagg}) rc=$?"
  done
}

log "1) restdisjoint16 rollouts (reuse ok)"
if [ ! -s "$REST/rollouts.jsonl" ]; then
  "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
    --queries-json "$REST/queries.json" --n-samples 4 \
    --out-dir "$REST" > "$LOG/collect_restdisjoint.log" 2>&1
  log "  collect rc=$?"
else
  log "  reuse $REST/rollouts.jsonl"
fi

log "2) bench-student rollouts (aime24/25+amc23, all 100 questions x4)"
declare -A NQ=([aime24]=30 [aime25]=30 [amc23]=40)
for b in aime24 aime25 amc23; do
  if [ ! -s "$BENCH/$b/rollouts.jsonl" ]; then
    "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
      --parquet "$DATA/val_$b.parquet" --n-queries "${NQ[$b]}" --n-samples 4 \
      --out-dir "$BENCH/$b" > "$LOG/collect_$b.log" 2>&1
    log "  $b rc=$?"
  else
    log "  reuse $BENCH/$b/rollouts.jsonl"
  fi
  ln -sf "$b/rollouts.jsonl" "$BENCH/$b.jsonl"
done

log "3) bench-pool build (16 stratified eval problems x64 -> select 4)"
if [ ! -s "$POOL/teacher_logp.jsonl" ]; then
  "$PY" -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" --stage all \
    --out-dir "$POOL" > "$LOG/build_pool.log" 2>&1
  log "  pool rc=$?"
else
  log "  reuse $POOL/teacher_logp.jsonl"
fi
PSELECTED=$(ls "$POOL"/heldout_selected_*.json | head -1)

log "4) aggregate RKL/FKL/JSD on restdisjoint16 (grouped)"
run_grouped restdisjoint "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json"

log "5) aggregate RKL/FKL/JSD on bench-student (grouped)"
run_grouped benchstudent "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --data-glob "$BENCH/*.jsonl" --max-response 7168

log "6) aggregate RKL/FKL/JSD on bench-pool (grouped)"
run_grouped benchpool "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --data "$POOL/teacher_logp.jsonl" --selected "$PSELECTED"

log "7) per-position npz on bench-pool (base+3 arms per group) + quadrants"
PPBATCH=3
i=0 gi=0
while [ $i -lt ${#ARMS[@]} ]; do
  grp=()
  while [ $i -lt ${#ARMS[@]} ] && [ ${#grp[@]} -lt $PPBATCH ]; do
    grp+=("${ARMS[$i]}"); i=$((i+1))
  done
  gi=$((gi+1))
  specs_for specs "${grp[@]}"
  out="$EV/positions_g${gi}.npz"
  if [ -s "$out" ]; then log "  reuse $out"; continue; fi
  "$PY" -I "$REPO/scripts/analysis/eval_holdout_bench_position.py" \
    --data "$POOL/teacher_logp.jsonl" --selected "$PSELECTED" \
    --models "${specs[@]}" --out "$out" \
    > "$LOG/positions_g${gi}.log" 2>&1
  log "  positions g${gi} rc=$?"
done

"$PY" -I "$REPO/scripts/analysis/analyze_holdout_bench_quadrants.py" \
  --positions "$EV"/positions_g*.npz \
  --out "$EV/QUADRANTS_zh.md" > "$LOG/quadrants.log" 2>&1
log "  quadrants rc=$?"

log "8) summary (old repl64 vs new clean sets)"
"$PY" -I "$REPO/scripts/analysis/summarize_holdout_entropy7_20261211.py" \
  > "$LOG/summary.log" 2>&1
log "  summary rc=$?"
touch "$LOG/DONE"
log "DONE"
