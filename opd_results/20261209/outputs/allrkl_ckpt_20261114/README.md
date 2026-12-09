# Fixed-pool all-RKL replay: step 200 / 250 checkpoints (2026-11-14)

## Why

The 500-step fixed-pool all-RKL run in `outputs/long_run_20261112/rkl`
did not save model weights (`weights_saved: false`). To evaluate whether
long all-position RKL training approaches normal OPD, we replay the same
run for 250 steps (identical config: 64 fixed trajectories, full-vocab RKL,
lr 1e-6, wd 0.01, bs 64 = all trajectories, seed 0) and save checkpoints at
step 200 and step 250.

Only change to `scripts/analysis/train_long_horizon_kl.py`: new
`--save-steps` option (checkpoints saved after the optimizer step).
Recording is disabled (`--record-n 1 --record-every 100000`), so the replay
adds no per-step disk writes.

## Run

Wrapper: `scripts/analysis/run_allrkl_ckpt_200_250_20261114.sh`
Logs: `outputs/logs/allrkl_ckpt_20261114/`

- Train: 250 steps, save `rkl/step_0200`, `rkl/step_0250`.
- Eval: `scripts/eval/eval_ckpt_bench.py`, aime24/aime25/amc23, n=4,
  max_tokens=32768, max_model_len=34000, non-thinking, base tokenizer
  (`/root/autodl-tmp/models/models/Qwen3-1.7B`) — identical protocol to
  `outputs/eval_curve_32k_nothink_n4` and `outputs/pilot_20261112/eval`.

## Results (macro acc, same protocol)

| tag | macro acc | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|
| base | 20.49% | 11.67% | 9.17% | 40.62% |
| fixed all-RKL 50 (pilot `full`) | 25.00% | 15.83% | 11.67% | 47.50% |
| **fixed all-RKL 200** | **34.58%** | 25.00% | 20.00% | 58.75% |
| **fixed all-RKL 250** | **35.49%** | 27.50% | 15.83% | 63.12% |
| normal OPD step_080 | 45.56% | 34.17% | 27.50% | 75.00% |

- 50→200: +9.63pp (95% CI [+5.56, +13.61])
- 200→250: +0.89pp (95% CI [−3.40, +5.14]) — plateau
- 250 − OPD80: −10.07pp (95% CI [−14.86, −5.56])

Full analysis: `REPORT_zh.md`; comparison script:
`scripts/analysis/compare_allrkl_opd_eval.py`.

## Entropy groups at step 200

`entropy_groups_step200/REPORT_zh.md` recomputes the full-vocabulary
`H_S` vs `H_T` split on the step-200 checkpoint (64 trajectories, 86,803
positions):

- Overall: H_S 0.2264 → 0.2084, H_T 0.2413; P(H_S>H_T) 57.6% → 48.8%.
- Step 200 strict split: H_S>H_T 42,320 (48.8%), mean RKL 0.275 (base
  0.443, −37.9%), share 52.8%; H_T>H_S 44,483 (51.2%), mean RKL 0.234
  (base 0.282, −16.9%), share 47.2%.
- Many near-ties (median |ΔH| = 2e-4); with margin 0.05 the two groups
  still carry 48.6% / 43.9% of RKL.
