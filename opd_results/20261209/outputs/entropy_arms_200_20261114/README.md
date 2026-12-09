# Dynamic-entropy RKL arms at 200 steps (2026-11-14)

Extends the two 50-step pilot arms from `outputs/pilot_20261112` to 200 steps.

| arm | direction | selected positions |
|---|---|---|
| `entropy_dyn` | `H_S < H_T` | teacher flatter than student |
| `entropy_gt` | `H_S > H_T` | student flatter than teacher |

- Training: `scripts/analysis/train_fixed_pool_dynamic_entropy.py`
  (mask recomputed every step from the current student), fixed 64
  trajectories, lr 1e-6, wd 0.01, bs 64, seed 0, margin 0, 200 steps.
- Wrapper: `scripts/analysis/run_entropy_arms_200_20261114.sh`
  (train arm → eval arm → train arm → eval arm).
- Checkpoints: `entropy_dyn/step_0200`, `entropy_gt/step_0200`.
- Eval: `scripts/eval/eval_ckpt_bench.py`, aime24/aime25/amc23, n=4,
  max_tokens=32768, max_model_len=34000, non-thinking, base tokenizer.
- Logs: `outputs/logs/entropy_arms_200_20261114/`.

## Reference: 50-step pilot (same protocol)

| arm | macro acc | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|
| entropy_dyn 50 | 25.69% | 19.17% | 11.67% | 46.25% |
| entropy_gt 50 | 22.08% | 14.17% | 10.83% | 41.25% |
| all-RKL 50 (full) | 25.00% | 15.83% | 11.67% | 47.50% |
| all-RKL 200 | 34.58% | 25.00% | 20.00% | 58.75% |
| all-RKL 250 | 35.49% | 27.50% | 15.83% | 63.12% |

At 50 steps `entropy_dyn` is +0.78pp vs full (CI [−2.15, +3.82]) and
`entropy_gt` is −2.89pp vs full (CI [−6.39, +0.56]).
