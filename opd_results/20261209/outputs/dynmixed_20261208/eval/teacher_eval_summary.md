# Teacher eval KL: per-arm summary

Teacher-generated aime24/aime25/amc23 trajectories (n=4, 32k),
full-vocab RKL/FKL. Reduction is relative to base.

## Overall

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4680 | - | 0.3230 | - |
| dynmixed | 0.4223 | +9.8% | 0.3222 | +0.2% |
| dynmixed_rev | 0.4865 | -3.9% | 0.2734 | +15.4% |

## aime24

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4712 | - | 0.3197 | - |
| dynmixed | 0.4265 | +9.5% | 0.3227 | -0.9% |
| dynmixed_rev | 0.4904 | -4.1% | 0.2735 | +14.5% |

## aime25

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4881 | - | 0.3334 | - |
| dynmixed | 0.4474 | +8.3% | 0.3317 | +0.5% |
| dynmixed_rev | 0.5134 | -5.2% | 0.2877 | +13.7% |

## amc23

| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |
|---|---:|---:|---:|---:|
| base | 0.4284 | - | 0.3109 | - |
| dynmixed | 0.3725 | +13.1% | 0.3053 | +1.8% |
| dynmixed_rev | 0.4339 | -1.3% | 0.2488 | +20.0% |
