# Teacher eval KL: per-arm summary

Teacher-generated aime24/aime25/amc23 trajectories (n=4, 32k),
full-vocab RKL/FKL. Reduction is relative to base.

## Overall

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4680 | - | 0.3230 | - |
| zeroconf_rkl | 0.4461 | +4.7% | 0.3140 | +2.8% |
| zeroconf_fkl | 0.4803 | -2.6% | 0.2864 | +11.3% |

## aime24

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4712 | - | 0.3197 | - |
| zeroconf_rkl | 0.4500 | +4.5% | 0.3127 | +2.2% |
| zeroconf_fkl | 0.4840 | -2.7% | 0.2860 | +10.5% |

## aime25

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4881 | - | 0.3334 | - |
| zeroconf_rkl | 0.4698 | +3.8% | 0.3248 | +2.6% |
| zeroconf_fkl | 0.5057 | -3.6% | 0.2987 | +10.4% |

## amc23

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4284 | - | 0.3109 | - |
| zeroconf_rkl | 0.3992 | +6.8% | 0.2975 | +4.3% |
| zeroconf_fkl | 0.4305 | -0.5% | 0.2659 | +14.5% |
