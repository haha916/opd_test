# Unified six-condition experiment

- states: `/content/drive/MyDrive/outputs/unified_six_20261126/states/states.jsonl` (280 states)
- runs: `fkl`, `rkl`
- reused old branches: `fkl`, `rkl`
- CIs: question-clustered paired bootstrap (bench+index).
- no CRN; each condition is sampled independently.

## expanded (200 states, 100 clusters)

| condition | n | acc |
|---|---:|---:|
| natural_fkl | 200 | 51.5% |
| forced_fkl | 200 | 51.1% |
| swap_rkl | 200 | 51.1% |
| natural_rkl | 200 | 49.2% |
| forced_rkl | 200 | 49.7% |
| swap_fkl | 200 | 50.9% |

| contrast | U [95% CI] | pos/neg |
|---|---:|---:|
| forced_fkl_minus_natural_fkl | -0.41 [-1.47, +0.62] (n=200) | 0.17/0.18 |
| forced_rkl_minus_natural_rkl | +0.50 [-0.62, +1.59] (n=200) | 0.23/0.21 |
| swap_fkl_minus_natural_rkl | +1.72 [-1.44, +5.03] (n=200) | 0.24/0.18 |
| natural_fkl_minus_swap_rkl | +0.34 [-2.22, +2.84] (n=200) | 0.18/0.21 |
| natural_fkl_minus_swap_fkl | +0.56 [-3.44, +4.25] (n=200) | 0.22/0.20 |
| swap_rkl_minus_natural_rkl | +1.94 [-0.81, +4.91] (n=200) | 0.23/0.19 |
| natural_fkl_minus_natural_rkl | +2.28 [+0.31, +4.56] (n=200) | 0.23/0.14 |
| forced_fkl_minus_forced_rkl | +1.38 [-0.62, +3.56] (n=200) | 0.26/0.19 |
| interaction | -1.38 [-6.03, +3.00] (n=200) | 0.23/0.26 |

**2x2 (distribution x continuation)**

| distribution \ continuation | FKL | RKL |
|---|---:|---:|
| FKL | natural_fkl 51.5% | swap_fkl 50.9% |
| RKL | swap_rkl 51.1% | natural_rkl 49.2% |

## teacher (80 states, 51 clusters)

| condition | n | acc |
|---|---:|---:|
| natural_fkl | 80 | 50.5% |
| forced_fkl | 80 | 52.2% |
| swap_rkl | 80 | 51.6% |
| natural_rkl | 80 | 49.4% |
| forced_rkl | 80 | 48.3% |
| swap_fkl | 80 | 47.0% |

| contrast | U [95% CI] | pos/neg |
|---|---:|---:|
| forced_fkl_minus_natural_fkl | +1.72 [-0.46, +4.01] (n=80) | 0.20/0.12 |
| forced_rkl_minus_natural_rkl | -1.09 [-4.22, +1.98] (n=80) | 0.17/0.19 |
| swap_fkl_minus_natural_rkl | -2.34 [-6.48, +1.74] (n=80) | 0.12/0.16 |
| natural_fkl_minus_swap_rkl | -1.09 [-4.22, +1.79] (n=80) | 0.09/0.14 |
| natural_fkl_minus_swap_fkl | +3.44 [-0.97, +7.83] (n=80) | 0.16/0.11 |
| swap_rkl_minus_natural_rkl | +2.19 [-2.50, +6.82] (n=80) | 0.20/0.15 |
| natural_fkl_minus_natural_rkl | +1.09 [-2.57, +4.55] (n=80) | 0.20/0.12 |
| forced_fkl_minus_forced_rkl | +3.91 [+0.65, +7.50] (n=80) | 0.21/0.10 |
| interaction | +1.25 [-4.52, +7.07] (n=80) | 0.17/0.14 |

**2x2 (distribution x continuation)**

| distribution \ continuation | FKL | RKL |
|---|---:|---:|
| FKL | natural_fkl 50.5% | swap_fkl 47.0% |
| RKL | swap_rkl 51.6% | natural_rkl 49.4% |

## ALL (280 states, 100 clusters)

| condition | n | acc |
|---|---:|---:|
| natural_fkl | 280 | 51.2% |
| forced_fkl | 280 | 51.4% |
| swap_rkl | 280 | 51.2% |
| natural_rkl | 280 | 49.2% |
| forced_rkl | 280 | 49.3% |
| swap_fkl | 280 | 49.8% |

| contrast | U [95% CI] | pos/neg |
|---|---:|---:|
| forced_fkl_minus_natural_fkl | +0.20 [-0.86, +1.31] (n=280) | 0.18/0.16 |
| forced_rkl_minus_natural_rkl | +0.04 [-1.06, +1.18] (n=280) | 0.21/0.21 |
| swap_fkl_minus_natural_rkl | +0.56 [-1.82, +3.05] (n=280) | 0.21/0.18 |
| natural_fkl_minus_swap_rkl | -0.07 [-2.33, +1.95] (n=280) | 0.16/0.19 |
| natural_fkl_minus_swap_fkl | +1.38 [-1.62, +4.44] (n=280) | 0.20/0.17 |
| swap_rkl_minus_natural_rkl | +2.01 [-0.51, +4.85] (n=280) | 0.23/0.18 |
| natural_fkl_minus_natural_rkl | +1.94 [+0.15, +3.97] (n=280) | 0.22/0.13 |
| forced_fkl_minus_forced_rkl | +2.10 [+0.28, +4.05] (n=280) | 0.24/0.16 |
| interaction | -0.62 [-4.25, +2.87] (n=280) | 0.21/0.23 |

**2x2 (distribution x continuation)**

| distribution \ continuation | FKL | RKL |
|---|---:|---:|
| FKL | natural_fkl 51.2% | swap_fkl 49.8% |
| RKL | swap_rkl 51.2% | natural_rkl 49.2% |
