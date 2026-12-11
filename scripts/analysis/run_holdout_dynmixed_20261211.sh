#!/bin/bash
# Clean (prompt-disjoint) held-out re-evaluation for THIS mirror's surviving
# arms that are NOT yet on git: dynmixed / dynmixed_rev (step_0200).
#
# The old held-out (selected_repl_64) reused the 16 training queries, so all
# previous repl64 reductions are inflated.  Three clean sets, none sharing a
# prompt with training (protocols per the 20261209 redo):
#   1. restdisjoint16 : 16 unseen train_rest queries x 4 base rollouts (64 traj)
#   2. bench-student  : aime24/aime25/amc23 100 questions x 4 (400 traj)
#   3. bench-pool     : 16 eval-benchmark questions x 64 rollouts -> 4/q (64 traj)
#                       + per-position npz for quadrant/entropy analysis
#
# Already re-evaluated on opd_test (skip, do not redo):
#   joint4 8 arms      branch heldout-disjoint-20261209
#   bal_quad 8 arms    branch bench-heldout-20261209
#   fkldom 4 arms      main results/fkldom_restdisjoint_20261210 (+bench)
#   mixed3arm          main results/mixed3arm_restdisjoint_20261210 (+bench)
#   entropy7 / mass    main results/holdout_disjoint_{entropy7,mass}_20261211
#   zc_rkl600/zc_fkl600/sumrf   main results/holdout_disjoint_zeroconf_20261211
# This machine's zc weights are covered by that zeroconf run (same paths).
#
# Usage:
#   bash scripts/analysis/run_holdout_clean_4arms_20261211.sh            # all
#   STAGE=collect2 bash ...   # one stage (queries1 collect1 collect2 pool3
#                             #          eval1 eval2 eval3 pos3 quad summary)
#   ARMS="name=path ..." bash ...   # different mirror's arm set
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=${BASE:-/root/autodl-tmp/models/models/Qwen3-1.7B}
TEACHER=${TEACHER:-/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507}
DATA=${DATA:-/root/autodl-tmp/models/datasets/grpo_processed}
REST=${REST:-$REPO/outputs/holdout_restdisjoint_20261211}
BENCH=${BENCH:-$REPO/outputs/holdout_bench_student_20261211}
POOL=${POOL:-$REPO/outputs/heldout_bench_20261211}
RES=${RES:-$REPO/results/heldout_clean_20261211}
LOG=${LOG:-$REPO/outputs/logs/holdout_clean_20261211}
STAGE=${STAGE:-all}

# ARMS: name=path pairs (default = arms not yet re-evaluated on git)
ARMS=${ARMS:-"dynmixed=$REPO/outputs/dynmixed_20261208/dynmixed/train/step_0200
dynmixed_rev=$REPO/outputs/dynmixed_20261208/dynmixed_rev/train/step_0200"}
# -> MODELS string "base=$BASE name=path ..." for the eval scripts
MODELS="base=$BASE"
while IFS= read -r pair; do
  [ -n "$pair" ] && MODELS+=" $pair"
done <<< "$ARMS"
NAMES=$(while IFS= read -r pair; do
  [ -n "$pair" ] && echo "${pair%%=*}"
done <<< "$ARMS" | tr '\n' ' ')

mkdir -p "$LOG" "$RES/eval" "$RES/eval/per_arm"

log() { echo "[$(date '+%F %T')] $*"; }

check_weight() {  # verify a checkpoint actually has safetensors
  local p="$1"
  ls "$p"/*.safetensors >/dev/null 2>&1 || { log "FATAL: no safetensors in $p"; exit 1; }
}
while IFS= read -r pair; do
  [ -n "$pair" ] && check_weight "${pair#*=}"
done <<< "$ARMS"

stage_queries1() {
  log "1) restdisjoint16: sample 16 prompt-disjoint train_rest queries (nothink)"
  "$PY" -I "$REPO/scripts/analysis/build_holdout_queries.py" \
    --rest-parquet "$DATA/train_rest.parquet" \
    --opd-parquet "$DATA/train_opd_5120.parquet" \
    --tokenizer-path "$BASE" --n 16 --seed 0 \
    --out "$REST/holdout_queries.json" 2>&1 | tee "$LOG/queries1.log"
  [ -s "$REST/holdout_queries.json" ] || { log "FATAL: queries1 failed"; exit 1; }
}

stage_collect1() {
  log "2) restdisjoint16: base-student rollouts (64 traj, training protocol)"
  "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
    --queries-json "$REST/holdout_queries.json" --n-samples 4 \
    --out-dir "$REST" > "$LOG/collect1.log" 2>&1
  local rc=$?
  log "   collect1 rc=$rc $(grep -o 'rollouts .*seqs.*' "$LOG/collect1.log" | head -1)"
  [ -s "$REST/rollouts.jsonl" ] || { log "FATAL: collect1 failed"; exit 1; }
}

stage_collect2() {
  log "3) bench-student: aime24/25 + amc23 rollouts (400 traj)"
  local -A NQ=([aime24]=30 [aime25]=30 [amc23]=40)
  for b in aime24 aime25 amc23; do
    if [ -s "$BENCH/$b/rollouts.jsonl" ]; then
      log "   reuse $BENCH/$b/rollouts.jsonl"
    else
      "$PY" -I "$REPO/scripts/analysis/collect_holdout_rollouts.py" \
        --parquet "$DATA/val_$b.parquet" --n-queries "${NQ[$b]}" --n-samples 4 \
        --out-dir "$BENCH/$b" > "$LOG/collect2_$b.log" 2>&1
      log "   $b rc=$?"
    fi
    ln -sf "$b/rollouts.jsonl" "$BENCH/$b.jsonl"
  done
}

stage_pool3() {
  log "4) bench-pool: queries -> rollouts -> teacher logp -> select (16q x 64)"
  "$PY" -I "$REPO/scripts/analysis/build_heldout_bench_pool.py" \
    --stage all --out-dir "$POOL" > "$LOG/pool3.log" 2>&1
  local rc=$?
  log "   pool3 rc=$rc $(tail -2 "$LOG/pool3.log" | head -1)"
  ls "$POOL"/heldout_selected_*.json >/dev/null 2>&1 \
    || { log "FATAL: pool3 failed"; exit 1; }
}

run_eval() {  # $1 script  $2 extra args...  $3 out json  $4 tag
  local script="$1"; shift
  local out="$1"; shift
  local tag="$1"; shift
  if [ -s "$out" ]; then log "   reuse $out"; return 0; fi
  "$PY" -I "$REPO/scripts/analysis/$script" \
    --models $MODELS --device cuda --chunk 64 "$@" \
    --out "$out" > "$LOG/eval_$tag.log" 2>&1
  local rc=$?
  log "   $tag rc=$rc"
  if [ $rc -ne 0 ]; then
    log "   combined run failed (likely OOM) -> per-arm fallback"
    while IFS= read -r pair; do
      [ -n "$pair" ] || continue
      local n="${pair%%=*}" p="${pair#*=}"
      "$PY" -I "$REPO/scripts/analysis/$script" \
        --models "base=$BASE" "$n=$p" --device cuda --chunk 64 "$@" \
        --out "$RES/eval/per_arm/${tag}_${n}.json" \
        > "$LOG/eval_${tag}_${n}.log" 2>&1
      log "     $n rc=$?"
    done <<< "$ARMS"
  fi
}

stage_eval1() {
  log "5) restdisjoint16 aggregate KL (base + arms, one process)"
  run_eval eval_holdout_kl.py "$RES/eval/holdout_restdisjoint.json" restdisjoint \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json"
  [ -s "$RES/eval/holdout_restdisjoint.json" ] || ls "$RES"/eval/per_arm/restdisjoint_*.json >/dev/null 2>&1 \
    || { log "FATAL: eval1 produced nothing"; exit 1; }
}

stage_eval2() {
  log "6) bench-student aggregate KL (base + arms)"
  run_eval eval_bench_student_kl.py "$RES/eval/bench_student_kl.json" benchstudent \
    --data-glob "$BENCH/*.jsonl" --max-response 7168
  [ -s "$RES/eval/bench_student_kl.json" ] || ls "$RES"/eval/per_arm/benchstudent_*.json >/dev/null 2>&1 \
    || { log "FATAL: eval2 produced nothing"; exit 1; }
}

stage_eval3() {
  local sel; sel=$(ls "$POOL"/heldout_selected_*.json | head -1)
  log "7) bench-pool aggregate KL, selected=$sel (base + 2 arms/group)"
  mapfile -t pairs < <(echo "$ARMS" | grep -v '^\s*$')
  local ngrp=$(( ( ${#pairs[@]} + 1 ) / 2 ))
  for gi in $(seq 1 "$ngrp"); do
    local start=$(( (gi - 1) * 2 ))
    local end=$(( start + 1 ))
    local specs="base=$BASE" tag=""
    local k pair
    for k in $(seq "$start" "$end"); do
      [ $k -lt ${#pairs[@]} ] || continue
      pair="${pairs[$k]}"
      specs+=" $pair"; tag+="${pair%%=*}_"
    done
    tag=${tag%_}
    [ -s "$RES/eval/group_${gi}_${tag}.json" ] \
      && { log "   reuse group $gi ($tag)"; continue; }
    "$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
      --data "$POOL/teacher_logp.jsonl" --selected "$sel" \
      --models $specs --device cuda --chunk 64 \
      --out "$RES/eval/group_${gi}_${tag}.json" \
      > "$LOG/eval_pool_g$gi.log" 2>&1
    log "   group $gi ($tag) rc=$?"
  done
}

stage_pos3() {
  local sel; sel=$(ls "$POOL"/heldout_selected_*.json | head -1)
  log "8) per-position npz (base + 2 arms/group)"
  mapfile -t pairs < <(echo "$ARMS" | grep -v '^\s*$')
  local ngrp=$(( ( ${#pairs[@]} + 1 ) / 2 ))
  for gi in $(seq 1 "$ngrp"); do
    local start=$(( (gi - 1) * 2 ))
    local end=$(( start + 1 ))
    local specs="base=$BASE"
    local k pair
    for k in $(seq "$start" "$end"); do
      [ $k -lt ${#pairs[@]} ] || continue
      pair="${pairs[$k]}"
      specs+=" $pair"
    done
    [ -s "$RES/eval/positions_g$gi.npz" ] \
      && { log "   reuse positions_g$gi.npz"; continue; }
    "$PY" -I "$REPO/scripts/analysis/eval_holdout_bench_position.py" \
      --data "$POOL/teacher_logp.jsonl" --selected "$sel" \
      --models $specs --device cuda \
      --out "$RES/eval/positions_g$gi.npz" \
      > "$LOG/pos_g$gi.log" 2>&1
    log "   positions_g$gi rc=$?"
  done
}

stage_quad() {
  log "9) quadrant table from per-position npz"
  [ -s "$RES/QUADRANTS_zh.md" ] && { log "   reuse QUADRANTS_zh.md"; return; }
  ls "$RES"/eval/positions_g*.npz >/dev/null 2>&1 \
    || { log "FATAL: no npz for quadrants"; exit 1; }
  # shellcheck disable=SC2086
  "$PY" -I "$REPO/scripts/analysis/analyze_holdout_bench_quadrants.py" \
    --positions "$RES"/eval/positions_g*.npz \
    --out "$RES/QUADRANTS_zh.md" > "$LOG/quad.log" 2>&1
  log "   quad rc=$?"
}

stage_summary() {
  log "10) old-vs-new summary"
  "$PY" -I "$REPO/scripts/analysis/summarize_holdout_disjoint_dynmixed.py" \
    --res-dir "$RES" --out "$RES/OLD_VS_NEW_zh.md" 2>&1 | tail -5
}

stage_collect_all() {
  if [ -s "$REST/rollouts.jsonl" ] && [ -s "$REST/selected_64.json" ]; then
    log "1-2) restdisjoint16 data already present (shared asset) -> reuse"
  else
    stage_queries1; stage_collect1
  fi
  stage_collect2
}
stage_eval_all() { stage_eval1; stage_eval2; stage_eval3; }

case "$STAGE" in
  all)
    stage_collect_all; stage_pool3
    stage_eval_all; stage_pos3; stage_quad; stage_summary ;;
  collect)  stage_collect_all ;;
  pool3)    stage_pool3 ;;
  eval)     stage_eval_all ;;
  pos3)     stage_pos3 ;;
  quad)     stage_quad ;;
  summary)  stage_summary ;;
  queries1) stage_queries1 ;;
  collect1) stage_collect1 ;;
  collect2) stage_collect2 ;;
  eval1)    stage_eval1 ;;
  eval2)    stage_eval2 ;;
  eval3)    stage_eval3 ;;
  *) log "unknown STAGE=$STAGE"; exit 1 ;;
esac
log "STAGE=$STAGE DONE"
