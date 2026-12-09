# Teacher eval KL: per-arm summary

Teacher-generated aime24/aime25/amc23 trajectories (n=4, 32k),
full-vocab RKL/FKL. Reduction is relative to base.

## Overall

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4680 | - | 0.3230 | - |
| mass_hi_rkl | 0.4413 | +5.7% | 0.3369 | -4.3% |
| mass_hi_fkl | 0.4851 | -3.7% | 0.2982 | +7.7% |
| mass_lo_fkl | 0.4752 | -1.5% | 0.2983 | +7.6% |
| mass_lo_rkl | 0.4386 | +6.3% | 0.3325 | -2.9% |

## aime24

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4712 | - | 0.3197 | - |
| mass_hi_rkl | 0.4447 | +5.6% | 0.3353 | -4.9% |
| mass_hi_fkl | 0.4871 | -3.4% | 0.2975 | +6.9% |
| mass_lo_fkl | 0.4785 | -1.5% | 0.2978 | +6.9% |
| mass_lo_rkl | 0.4421 | +6.2% | 0.3310 | -3.5% |

## aime25

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4881 | - | 0.3334 | - |
| mass_hi_rkl | 0.4664 | +4.4% | 0.3478 | -4.3% |
| mass_hi_fkl | 0.5128 | -5.1% | 0.3108 | +6.8% |
| mass_lo_fkl | 0.5016 | -2.8% | 0.3100 | +7.0% |
| mass_lo_rkl | 0.4631 | +5.1% | 0.3422 | -2.6% |

## amc23

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4284 | - | 0.3109 | - |
| mass_hi_rkl | 0.3926 | +8.4% | 0.3211 | -3.3% |
| mass_hi_fkl | 0.4346 | -1.4% | 0.2775 | +10.7% |
| mass_lo_fkl | 0.4244 | +0.9% | 0.2792 | +10.2% |
| mass_lo_rkl | 0.3909 | +8.8% | 0.3187 | -2.5% |
