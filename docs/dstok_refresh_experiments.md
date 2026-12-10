# Refresh vs reuse experiments (dstok line)

Family of experiments around one question: **when does a frozen trajectory pool
stop teaching the student, and when is it worth spending rollout budget to
refresh it?**

Common config throughout: student DeepSeek-R1-Distill-Qwen-1.5B, teacher
JustRL-DeepSeek-1.5B (live forward), fixed-trajectory OPD
(see `docs/fixed_traj_training.md`), reverse KL with token-mean normalization,
lr 3e-6, bs 64, the k500_64 pool (64 DAPO prompts, teacher-scored).

Readouts:

- **acc** — held-out 64 DAPO questions (disjoint from the training 52 prompts),
  n=8, T=1.0, math_reward (`eval_dstok_heldout_acc.py`); question-cluster
  bootstrap for CIs.
- **KL** — full-vocab per-token KL(S||T) *and* KL(T||S) on frozen prefixes
  (`analyze_teacher_eval_token_probabilities.py`); teacher forward is run once
  per prefix set and cached. Prefix sets: heldout (student's current
  distribution) + each arm's own training pool.

## Experiments

| Script | Question | Status |
|---|---|---|
| `scripts/opd/run_dstok_tokenmean_30step.sh` | stage-1: 30 steps on k500_64 | done — 55.50 3-bench, 0/400 loop pathology, boxed 400/400 |
| `scripts/opd/run_dstok_abc.sh` | stage-1 → 60: A continue old pool / B base-resampled pool / C stage-1-resampled pool | done — A 58.25 / B 59.75 / C 61.00 (3-bench) |
| `scripts/opd/run_dstok_forkprobe.sh` | fork at stage-1 steps 15/30/45; A vs B vs C at equal token budget, 1×/2× | done — see below |
| `scripts/opd/run_dstok_reuse_curve.sh` (+ `_kl_only.sh` recovery) | marginal value of the Nth reuse of one pool (fork t=1/2/4/8/16, A reuse vs C fresh, +4 steps each) | done — see below |
| `scripts/opd/run_dstok_rolling_pool.sh` | rolling 25%/step refresh vs full refresh every 4 steps vs on-policy, generation budget matched | blocked — needs the `opd.rolling_refresh` trainer patch (not in this repo) |
| `scripts/opd/run_dstok_reuse_curve_long50.sh` | long-horizon A vs C from the t=16 fork, 50 steps, ckpts at 25/50 | written, not launched |

Helpers: `scripts/opd/build_dstok_heldout_items.py` (held-out prompt set),
`scripts/eval/eval_dstok_heldout_acc.py`, `scripts/eval/summarize_dstok_forkprobe.py`,
`scripts/eval/summarize_dstok_reuse_curve.py`.

## Results snapshot

### ABC (stage-1 → 60 steps)
A (same pool) 58.25 ≈ B (fresh base pool) 59.75 (Δ within ±2.5pp noise);
C (stage-1-resampled pool) 61.00 — directionally best, all arms clean
(loop 0/400). Fixed-trajectory per-step efficiency again above on-policy at
matched steps.

### Fork probe (transfer of old-pool supervision at three fork points)
- **mid fork (step 30)**: old pool A still transfers fully — a45 69.14 (+6.25)
  ≥ C 68.36 ≥ B; heldout KL drops in all arms. Refresh not worth it.
- **early fork (step 15)**: student still near base, inconclusive
  (B 69.73 > A 68.16 > C 66.41, everything improves a lot).
- **late fork (step 45)**: refresh condition appears only here and only at 2×
  budget: c73 71.09 (+5.47) vs a75 67.58 (+1.95, **A regresses** from its 1×
  70.51). 64×8 → SE≈2pp, so the 3.5pp gap is borderline.
- Key methodological finding: at the late fork **A's heldout KL keeps falling**
  (0.0094→0.0076) while its acc regresses — frozen-prefix KL is *not* a
  sufficient transfer criterion; acc must be read too.

### Reuse curve (how many times can one pool be reused?)
- **KL**: A (old pool, reuse #k) ≈ C (fresh pool) at every use count — heldout
  per-fork diffs ~1e-4, sign mixed; P0 prefix KL F falls monotonically with
  reuse 0.1195→0.0499 (t=1→16), marginal 4-step drop peaks at t=8, non-monotonic.
- **acc**: A > C at **all 5 forks** (+1.37/+1.37/+2.93/+1.37/+1.56, pooled
  +1.72pp, CI [−0.04,+3.63]) — the old pool is never worse and slightly better
  than a fresh student-resampled pool at matched +4-step budgets.
- Teacher reference acc 75.78.

### Readout tension between the two experiments
The fork probe says refreshing pays off only at the late fork with 2× budget
(C wins, A regresses); the reuse curve says at small matched budgets the old
pool is indistinguishable on KL and *ahead* on acc at every fork point. Both
results are in-distribution-freezing artifacts to some extent (each arm is
lowest-KL on its own pool); the acc probe, not KL, is what separates arms.
This branch exists to make both pipelines reproducible so the discrepancy can
be probed (see `run_dstok_reuse_curve_long50.sh` for the planned long-horizon
A-vs-C run).

## Dependencies / provenance

Scripts were developed in the OPSD working repo and use its repo-relative
paths (`scripts/opd/train_opd.sh`, `scripts/eval/...`). They require the
fixed-trajectory machinery already on `main` (FixedTrajectoryAgentLoop,
`OPD_TEACHER_LOGITS_DIR` cache / live-teacher mode, `TRAIN_PARQUET` override).

`run_dstok_rolling_pool.sh` additionally requires the **`opd.rolling_refresh`**
trainer patch (rotating slice of the pool refreshed in-place every step; env
`OPD_ROLLING_REFRESH`), which currently lives only in the OPSD working tree
and is *not* ported into this repo. Port it before running that script.
