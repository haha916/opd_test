# Intervention check (corrected R/P extraction)

- states: `panel_fixed/states.jsonl` (15 states)
- distributions: `panel_fixed/distributions.npz` (vocab=151936)
- R non-empty: 13 / 15; P non-empty: 4 / 15

## Acceptance checks

| condition | targets>0 | direction ok | targets=0 | unchanged ok | max stop dev | max \|sum-1\| | pass |
|---|---:|---:|---:|---:|---:|---:|---|
| withdraw_R | 13 | 13 | 2 | 2 | 0.00e+00 | 2.22e-16 | PASS |
| inject_R | 13 | 13 | 2 | 2 | 0.00e+00 | 4.44e-16 | PASS |
| withdraw_P | 4 | 4 | 11 | 11 | 0.00e+00 | 2.22e-16 | PASS |
| inject_P | 4 | 4 | 11 | 11 | 0.00e+00 | 2.22e-16 | PASS |
| withdraw_both | 14 | 14 | 1 | 1 | 0.00e+00 | 2.22e-16 | PASS |
| inject_both | 14 | 14 | 1 | 1 | 0.00e+00 | 4.44e-16 | PASS |
| original | 0 | 0 | 15 | 15 | 0.00e+00 | 3.33e-16 | PASS |

## R mass on the 13 states with a recovery set

- FKL mass on R: **2.88%**; RKL mass on R: **0.57%**
- after withdraw_R: 0.57% (moved -2.310%)
- after inject_R: 2.88% (moved +2.310%)

| state | group | nR | nP | R mass FKL | R mass RKL | withdraw_R → | inject_R → |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | G1 | 3 | 1 | 5.14% | 1.21% | 1.21% | 5.14% |
| 1 | G1 | 1 | 0 | 1.54% | 0.51% | 0.51% | 1.54% |
| 2 | G1 | 2 | 0 | 3.07% | 0.63% | 0.63% | 3.07% |
| 3 | G1 | 2 | 0 | 2.94% | 0.74% | 0.74% | 2.94% |
| 4 | G1 | 1 | 0 | 3.09% | 0.56% | 0.56% | 3.09% |
| 5 | G2 | 2 | 0 | 8.50% | 0.62% | 0.62% | 8.50% |
| 6 | G2 | 1 | 0 | 1.17% | 0.38% | 0.38% | 1.17% |
| 7 | G2 | 1 | 0 | 1.41% | 0.41% | 0.41% | 1.41% |
| 8 | G2 | 0 | 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| 9 | G2 | 0 | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| 10 | G3 | 1 | 1 | 1.98% | 0.05% | 0.05% | 1.98% |
| 11 | G3 | 1 | 0 | 1.59% | 0.69% | 0.69% | 1.59% |
| 12 | G3 | 2 | 0 | 4.22% | 0.75% | 0.75% | 4.22% |
| 13 | G3 | 1 | 0 | 1.42% | 0.66% | 0.66% | 1.42% |
| 14 | G3 | 1 | 1 | 1.32% | 0.14% | 0.14% | 1.32% |

## Result

**PASS**
