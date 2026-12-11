#!/bin/bash
# Prompt-disjoint heldout KL re-eval for THIS mirror's surviving weights:
#   zeroconf_20261206 ext arms (zeroconf_rkl / zeroconf_fkl, step_0600)
#   + traj_run_sumrf_20261204 step_0200 as cross-mirror anchor arm.
#
# Everything else this mirror ever trained (bal_joint4, bal_quad, mass_select,
# mixed_loss_3arm, zeroconf step_0200, ...) has NO weights left locally, and
# the arms that still exist anywhere already have clean re-evals on
# opd_test (results/fkldom_*, results/mixed3arm_*, results/holdout_disjoint_mass_20261211,
# branch bench-heldout-20261209) -> skipped per the task note.
#
# Protocol = the 20261209-12-11 redo series:
#   1. restdisjoint16: data reused VERBATIM from opd_test main
#      results/holdout_disjoint_mass_20261211/data/restdisjoint16/ (same 16
#      unseen train_rest queries, same base rollouts -> directly comparable
#      with the mass/sumrf redo numbers);
#   2. bench-student: same aime24/aime25/amc23 questions (30/30/40) as the
#      mass redo, fresh local base rollouts (n=4/question = 400 traj);
#   3. bench-pool: same 16 eval-benchmark problems as every mirror
#      (queries.json blob 0beedc8...), fresh local rollouts 64/query ->
#      teacher logp -> select 4/query = 64 traj; per-position npz + quadrant
#      tables (protocol of heldout_bench_fkldom/mixed3arm_20261210).
#
# Old contaminated (repl64) numbers for the SAME s600 weights:
#   outputs/zeroconf_20261206/eval/ext/holdout_pos_zeroconf_{rkl,fkl}_s600.summary.json
# Old step_0200 rows (weights deleted, historical only):
#   outputs/zeroconf_20261206/eval/holdout_repl64.json
# Old products are never overwritten: every new file lands in
#   outputs/holdout_zeroconf_20261211/

set -uo pipefail
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
W=$REPO/outputs/holdout_zeroconf_20261211
EV=$W/eval
LOG=$W/logs
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
ZCR=$REPO/outputs/zeroconf_20261206/zeroconf_rkl/train_ext/run1/step_0600
ZCF=$REPO/outputs/zeroconf_20261206/zeroconf_fkl/train_ext/run1/step_0600
SUMRF=$REPO/outputs/traj_run_sumrf_20261204/train/step_0200
MODELS="base=$BASE zc_rkl_s600=$ZCR zc_fkl_s600=$ZCF sumrf=$SUMRF"
REST=$W/data/restdisjoint16
BENCH=$W/data/bench_student
POOL=$W/benchpool
mkdir -p "$EV" "$LOG" "$POOL"
cd "$REPO"   # self-check and python snippets use repo-relative paths
declare -A NQ=( [aime24]=120 [aime25]=120 [amc23]=160 )   # required traj counts

say() { echo "[$(date '+%F %T')] $*"; }

say "self-check: restdisjoint16 cleanliness (ban vs OPD-5120, vs training 16)"
$PY -I - <<'EOF' 2>&1 | tee "$LOG/selfcheck_cleanliness.log"
import json, re
import pandas as pd
from transformers import AutoTokenizer
W = "outputs/holdout_zeroconf_20261211"
tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/models/models/Qwen3-1.7B")
def nk(s): return "".join(str(s).split()).lower()
def user_text(ids):
    t = tok.decode(ids)
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", t, re.DOTALL)
    return m.group(1) if m else t

q = json.load(open(f"{W}/data/restdisjoint16/queries.json"))
opd = pd.read_parquet("/root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet")
opd_keys = set()
for _, r in opd.iterrows():
    m = r["prompt"]
    txt = " ".join(x.get("content","") for x in m if x.get("role")=="user") if isinstance(m, list) else str(m)
    opd_keys.add(nk(txt))
print("ban keys (OPD-5120 unique user-content):", len(opd_keys))
print("restdisjoint16 vs OPD-5120 overlap:",
      sum(nk(q[i]["query"]) in opd_keys for i in range(len(q))), "/", len(q))

sel = json.load(open("tasks/zeroconf_20261206/selected_repl_64.json"))
pool = [json.loads(l) for l in open("outputs/multiquery_fixed_20261109/teacher_logp.jsonl")]
tr_keys = {nk(user_text(pool[i]["prompt_ids"])) for i in sel}
rest_keys = {nk(user_text(it["prompt_ids"])) for it in q}
print("training 16 queries unique:", len(tr_keys))
print("restdisjoint16 vs training-16 overlap:", len(rest_keys & tr_keys))
n = 0
for line in open(f"{W}/data/restdisjoint16/rollouts.jsonl"):
    n += 1
print("restdisjoint16 rollouts traj:", n)
EOF

say "A1) bench-student rollouts (base student, n=4/question, training protocol)"
for b in aime24 aime25 amc23; do
  if [ -s "$BENCH/$b/rollouts.jsonl" ]; then
    say "  reuse $BENCH/$b/rollouts.jsonl"
  else
    $PY -I "$W/scripts/collect_holdout_rollouts.py" \
      --queries-json "$BENCH/$b/queries.json" --n-samples 4 \
      --out-dir "$BENCH/$b" > "$LOG/collect_$b.log" 2>&1
    rc=$?
    say "  $b collect rc=$rc $(tail -1 "$LOG/collect_$b.log")"
    [ $rc -ne 0 ] && { say "  ABORT at $b"; exit 1; }
  fi
  n=$(wc -l < "$BENCH/$b/rollouts.jsonl")
  if [ "$n" -ne "${NQ[$b]}" ]; then
    say "  ABORT: $b traj count $n != ${NQ[$b]} (bybench bounds depend on it)"
    exit 1
  fi
  ln -sf "$b/rollouts.jsonl" "$BENCH/$b.jsonl"
done

say "A2) concat bench rollouts (order aime24,aime25,amc23 -> bybench bounds)"
# NOTE: concat lives OUTSIDE $BENCH so the *.jsonl glob used for per-bench
# labels never sees the merged file (that would double-count every traj).
ALLR=$W/data/bench_all_rollouts.jsonl
ALLS=$W/data/bench_all_selected.json
if [ ! -s "$ALLR" ]; then
  cat "$BENCH/aime24/rollouts.jsonl" "$BENCH/aime25/rollouts.jsonl" \
      "$BENCH/amc23/rollouts.jsonl" > "$ALLR"
fi
$PY -I -c "
import json
n = sum(1 for _ in open('$ALLR'))
json.dump(list(range(n)), open('$ALLS','w'))
print(f'  bench_all_rollouts: {n} traj')"
touch "$LOG/A_DONE"

say "A3) aggregated RKL/FKL/JSD on restdisjoint16 (single pass, 4 students)"
if [ ! -s "$EV/holdout_restdisjoint.json" ]; then
  $PY -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json" \
    --models $MODELS --device cuda --chunk 64 \
    --out "$EV/holdout_restdisjoint.json" > "$LOG/eval_rest.log" 2>&1
  say "  restdisjoint eval rc=$?"
else
  say "  reuse holdout_restdisjoint.json"
fi

say "A4) aggregated RKL/FKL on bench-student (single pass)"
if [ ! -s "$EV/bench_student_kl.json" ]; then
  $PY -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
    --data-glob "$BENCH/*.jsonl" --max-response 7168 \
    --models $MODELS --device cuda --chunk 64 \
    --out "$EV/bench_student_kl.json" > "$LOG/eval_bench.log" 2>&1
  say "  bench-student eval rc=$?"
else
  say "  reuse bench_student_kl.json"
fi

say "A5) per-position npz on restdisjoint16"
if [ ! -s "$EV/holdout_restdisjoint_position_kl.npz" ]; then
  $PY -I "$W/scripts/eval_holdout_position_kl.py" \
    --data "$REST/rollouts.jsonl" --selected "$REST/selected_64.json" \
    --models $MODELS --device cuda --chunk 128 \
    --out "$EV/holdout_restdisjoint_position_kl.npz" > "$LOG/npz_rest.log" 2>&1
  say "  rest npz rc=$?"
else
  say "  reuse rest npz"
fi

say "A6) per-position npz on bench-student (all 400 traj)"
if [ ! -s "$EV/bench_student_position_kl.npz" ]; then
  $PY -I "$W/scripts/eval_holdout_position_kl.py" \
    --data "$ALLR" --selected "$ALLS" \
    --models $MODELS --device cuda --chunk 128 \
    --out "$EV/bench_student_position_kl.npz" > "$LOG/npz_bench.log" 2>&1
  say "  bench npz rc=$?"
else
  say "  reuse bench npz"
fi

say "A7) per-bench table + quadrant tables (restdisjoint + bench-student)"
if [ -s "$EV/bench_student_position_kl.npz" ] && [ ! -s "$EV/bench_student_bybench.md" ]; then
  $PY -I "$W/scripts/bybench_from_npz.py" \
    --npz "$EV/bench_student_position_kl.npz" \
    --out "$EV/bench_student_bybench.md" > "$LOG/bybench.log" 2>&1
  say "  bybench rc=$?"
fi
$PY -I "$W/scripts/analyze_holdout_quadrant_arms.py" \
  --npz restdisjoint="$EV/holdout_restdisjoint_position_kl.npz" \
       benchstudent="$EV/bench_student_position_kl.npz" \
  --arms zc_rkl_s600=rkl zc_fkl_s600=fkl sumrf=sum \
  --out "$EV/holdout_quadrant_summary.md" \
  --json "$EV/holdout_quadrant_summary.json" > "$LOG/quadrants.log" 2>&1
say "  quadrants rc=$?"

say "A8) new-vs-old summary table"
$PY -I "$W/scripts/summarize_holdout_disjoint_zeroconf.py" \
  --eval-dir "$EV" > "$LOG/summary.log" 2>&1
say "  summary rc=$?"
touch "$LOG/A_ALLDONE"

say "B1) bench-pool: reuse canonical 16-problem queries.json (blob 0beedc8)"
if [ ! -s "$POOL/queries.json" ]; then
  cp "$W/data/benchpool_queries.json" "$POOL/queries.json"
fi
$PY -I -c "import json;print('  bench-pool queries:', len(json.load(open('$POOL/queries.json'))))"

if [ ! -s "$POOL/heldout_selected_64.json" ]; then
  say "B2) bench-pool rollouts (64/query)"
  $PY -I "$W/scripts/build_heldout_bench_pool.py" --stage rollouts \
    --out-dir "$POOL" > "$LOG/pool_rollouts.log" 2>&1
  say "  rollouts rc=$?"
  say "B3) bench-pool teacher logp"
  $PY -I "$W/scripts/build_heldout_bench_pool.py" --stage teacher \
    --out-dir "$POOL" > "$LOG/pool_teacher.log" 2>&1
  say "  teacher rc=$?"
  say "B4) bench-pool select 4/query"
  $PY -I "$W/scripts/build_heldout_bench_pool.py" --stage select \
    --out-dir "$POOL" > "$LOG/pool_select.log" 2>&1
  say "  select rc=$?"
else
  say "  reuse bench-pool (selected_64 present)"
fi
SELECTED=$(ls "$POOL"/heldout_selected_*.json 2>/dev/null | head -1)
if [ -z "$SELECTED" ]; then say "ABORT: no bench-pool selection"; exit 1; fi
say "  selected: $SELECTED"

say "B5) aggregated RKL/FKL/JSD on bench-pool (single pass)"
if [ ! -s "$EV/benchpool_group.json" ]; then
  $PY -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
    --data "$POOL/teacher_logp.jsonl" --selected "$SELECTED" \
    --models $MODELS --device cuda --chunk 64 \
    --out "$EV/benchpool_group.json" > "$LOG/eval_pool.log" 2>&1
  say "  bench-pool eval rc=$?"
else
  say "  reuse benchpool_group.json"
fi

say "B6) per-position npz on bench-pool (base+3 arms, one group)"
if [ ! -s "$EV/positions_g1.npz" ]; then
  $PY -I "$W/scripts/eval_holdout_bench_position.py" \
    --data "$POOL/teacher_logp.jsonl" --selected "$SELECTED" \
    --models $MODELS \
    --out "$EV/positions_g1.npz" > "$LOG/positions_g1.log" 2>&1
  say "  positions rc=$?"
else
  say "  reuse positions_g1.npz"
fi

say "B7) bench-pool quadrant tables"
$PY -I "$W/scripts/analyze_holdout_bench_quadrants.py" \
  --positions "$EV/positions_g1.npz" \
  --models zc_rkl_s600 zc_fkl_s600 sumrf \
  --out "$EV/QUADRANTS_zh.md" > "$LOG/quadrants_pool.log" 2>&1
say "  quadrants pool rc=$?"
touch "$LOG/ALLDONE"
say "ALL DONE"
