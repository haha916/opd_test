# Panel: entry utilities and probability interventions

- states: `/content/drive/MyDrive/outputs/exploration_20261122/panel_fixed/states.jsonl` (15 states)
- CIs: question-clustered paired bootstrap (resample bench+index, keep all positions).

> ⚠️ The probability-intervention rows below come from the pre-fix run, which
> read R/P from the wrong state keys and was a no-op; they are sampling noise.
> See `intervention_check/INTERVENTION_CHECK.md` for the corrected surgery and
> rerun the `intervention_v2` stage before using intervention results.

## Entry branches

### mu = fixedfkl

| entry | n | acc | U vs natural [95% CI] | pos/neg |
|---|---:|---:|---:|---:|
| control | 13 | 33.7% | -1.92 [-9.62, +3.12] (n=13) | 0.15/0.15 |
| natural | 15 | 34.2% | +0.00 [+0.00, +0.00] (n=15) | 0.00/0.00 |
| p | 4 | 15.6% | +0.00 [+0.00, +0.00] (n=4) | 0.00/0.00 |
| r | 13 | 38.5% | +2.88 [-3.12, +8.65] (n=13) | 0.31/0.23 |
| rkl | 15 | 38.3% | +4.17 [-0.89, +8.82] (n=15) | 0.27/0.13 |

| pairwise | U [95% CI] |
|---|---:|
| r_vs_control | +4.81 [+1.04, +9.38] (n=13) |
| r_vs_p | +0.00 [-12.50, +12.50] (n=3) |
| r_vs_rkl | +0.00 [-5.15, +5.21] (n=13) |
| p_vs_control | +4.17 [+0.00, +12.50] (n=3) |
| p_vs_r | +0.00 [-12.50, +12.50] (n=3) |
| p_vs_rkl | -6.25 [-18.75, +0.00] (n=4) |
| rkl_vs_control | +4.81 [+0.00, +9.62] (n=13) |
| rkl_vs_r | +0.00 [-5.21, +5.15] (n=13) |
| rkl_vs_p | +6.25 [+0.00, +18.75] (n=4) |
| control_vs_r | -4.81 [-9.38, -1.04] (n=13) |
| control_vs_p | -4.17 [-12.50, +0.00] (n=3) |
| control_vs_rkl | -4.81 [-9.62, +0.00] (n=13) |

**fixedfkl · r vs natural by group**

| bucket | n | U [95% CI] |
|---|---:|---:|
| G1 | 5 | -2.50 [-10.00, +5.00] (n=5) |
| G2 | 3 | +12.50 [+0.00, +25.00] (n=3) |
| G3 | 5 | +2.50 [-7.50, +15.00] (n=5) |

**fixedfkl · r vs natural by p_T**

| bucket | n | U [95% CI] |
|---|---:|---:|
| p_T[10,20%) | 11 | +5.68 [-1.25, +11.36] (n=11) |

**fixedfkl · r vs natural by delta_p**

| bucket | n | U [95% CI] |
|---|---:|---:|
| Δp(0,1%] | 5 | +2.50 [-7.50, +15.00] (n=5) |
| Δp(1,5%] | 7 | +3.57 [-3.57, +12.50] (n=7) |

### mu = fixedrkl

| entry | n | acc | U vs natural [95% CI] | pos/neg |
|---|---:|---:|---:|---:|
| control | 13 | 31.7% | +2.88 [-5.68, +9.17] (n=13) | 0.31/0.15 |
| natural | 15 | 28.3% | +0.00 [+0.00, +0.00] (n=15) | 0.00/0.00 |
| p | 4 | 15.6% | -3.12 [-18.75, +9.38] (n=4) | 0.25/0.25 |
| r | 13 | 26.0% | -2.88 [-7.69, +1.15] (n=13) | 0.15/0.31 |
| rkl | 15 | 30.8% | +2.50 [-5.77, +10.42] (n=15) | 0.27/0.20 |

| pairwise | U [95% CI] |
|---|---:|
| r_vs_control | -5.77 [-12.50, +1.14] (n=13) |
| r_vs_p | +4.17 [+0.00, +12.50] (n=3) |
| r_vs_rkl | -7.69 [-13.39, -2.27] (n=13) |
| p_vs_control | +0.00 [+0.00, +0.00] (n=3) |
| p_vs_r | -4.17 [-12.50, +0.00] (n=3) |
| p_vs_rkl | +3.12 [-12.50, +25.00] (n=4) |
| rkl_vs_control | +1.92 [-5.36, +8.60] (n=13) |
| rkl_vs_r | +7.69 [+2.27, +13.39] (n=13) |
| rkl_vs_p | -3.12 [-25.00, +12.50] (n=4) |
| control_vs_r | +5.77 [-1.14, +12.50] (n=13) |
| control_vs_p | +0.00 [+0.00, +0.00] (n=3) |
| control_vs_rkl | -1.92 [-8.60, +5.36] (n=13) |

**fixedrkl · r vs natural by group**

| bucket | n | U [95% CI] |
|---|---:|---:|
| G1 | 5 | -2.50 [-15.00, +7.50] (n=5) |
| G2 | 3 | -8.33 [-12.50, +0.00] (n=3) |
| G3 | 5 | +0.00 [-7.50, +7.50] (n=5) |

**fixedrkl · r vs natural by p_T**

| bucket | n | U [95% CI] |
|---|---:|---:|
| p_T[10,20%) | 11 | -2.27 [-7.95, +2.50] (n=11) |

**fixedrkl · r vs natural by delta_p**

| bucket | n | U [95% CI] |
|---|---:|---:|
| Δp(0,1%] | 5 | +0.00 [-7.50, +7.50] (n=5) |
| Δp(1,5%] | 7 | -3.57 [-12.50, +4.17] (n=7) |

### mu = teacher

| entry | n | acc | U vs natural [95% CI] | pos/neg |
|---|---:|---:|---:|---:|
| control | 13 | 63.5% | -2.88 [-11.36, +3.85] (n=13) | 0.08/0.23 |
| natural | 15 | 67.5% | +0.00 [+0.00, +0.00] (n=15) | 0.00/0.00 |
| p | 4 | 62.5% | +3.12 [-9.38, +18.75] (n=4) | 0.25/0.25 |
| r | 13 | 60.6% | -5.77 [-13.64, +0.00] (n=13) | 0.00/0.23 |
| rkl | 15 | 55.8% | -11.67 [-25.00, -1.67] (n=15) | 0.13/0.40 |

| pairwise | U [95% CI] |
|---|---:|
| r_vs_control | -2.88 [-10.71, +3.57] (n=13) |
| r_vs_p | -12.50 [-37.50, +0.00] (n=3) |
| r_vs_rkl | -0.96 [-6.73, +3.33] (n=13) |
| p_vs_control | +0.00 [+0.00, +0.00] (n=3) |
| p_vs_r | +12.50 [+0.00, +37.50] (n=3) |
| p_vs_rkl | +15.62 [-6.25, +46.88] (n=4) |
| rkl_vs_control | -1.92 [-7.29, +3.12] (n=13) |
| rkl_vs_r | +0.96 [-3.33, +6.73] (n=13) |
| rkl_vs_p | -15.62 [-46.88, +6.25] (n=4) |
| control_vs_r | +2.88 [-3.57, +10.71] (n=13) |
| control_vs_p | +0.00 [+0.00, +0.00] (n=3) |
| control_vs_rkl | +1.92 [-3.12, +7.29] (n=13) |

**teacher · r vs natural by group**

| bucket | n | U [95% CI] |
|---|---:|---:|
| G1 | 5 | -5.00 [-15.00, +0.00] (n=5) |
| G2 | 3 | -12.50 [-37.50, +0.00] (n=3) |
| G3 | 5 | -2.50 [-7.50, +0.00] (n=5) |

**teacher · r vs natural by p_T**

| bucket | n | U [95% CI] |
|---|---:|---:|
| p_T[10,20%) | 11 | -6.82 [-15.00, +0.00] (n=11) |

**teacher · r vs natural by delta_p**

| bucket | n | U [95% CI] |
|---|---:|---:|
| Δp(0,1%] | 5 | -2.50 [-7.50, +0.00] (n=5) |
| Δp(1,5%] | 7 | -8.93 [-22.92, +0.00] (n=7) |

## Probability interventions

### mu = fkl

| condition | n | acc | U vs original [95% CI] | pos/neg |
|---|---:|---:|---:|---:|
| original | 15 | 32.5% | +0.00 [+0.00, +0.00] (n=15) | 0.00/0.00 |
| sham | 15 | 32.5% | +0.00 [-11.77, +15.18] (n=15) | 0.20/0.20 |
| withdraw_P | 15 | 31.7% | -0.83 [-4.41, +3.57] (n=15) | 0.13/0.13 |
| withdraw_R | 15 | 33.3% | +0.83 [+0.00, +2.88] (n=15) | 0.07/0.00 |
| withdraw_both | 15 | 27.5% | -5.00 [-11.11, +1.92] (n=15) | 0.13/0.33 |

| pairwise | U [95% CI] |
|---|---:|
| original_vs_sham | +0.00 [-15.18, +11.77] (n=15) |
| sham_vs_original | +0.00 [-11.77, +15.18] (n=15) |
| withdraw_P_vs_sham | -0.83 [-13.46, +8.82] (n=15) |
| withdraw_P_vs_original | -0.83 [-4.41, +3.57] (n=15) |
| withdraw_R_vs_sham | +0.83 [-14.42, +12.50] (n=15) |
| withdraw_R_vs_original | +0.83 [+0.00, +2.88] (n=15) |
| withdraw_both_vs_sham | -5.00 [-17.50, +4.17] (n=15) |
| withdraw_both_vs_original | -5.00 [-11.11, +1.92] (n=15) |

### mu = rkl

| condition | n | acc | U vs original [95% CI] | pos/neg |
|---|---:|---:|---:|---:|
| inject_P | 15 | 24.2% | -4.17 [-10.29, +2.88] (n=15) | 0.20/0.27 |
| inject_R | 15 | 28.3% | +0.00 [-5.00, +5.83] (n=15) | 0.13/0.13 |
| inject_both | 15 | 27.5% | -0.83 [-8.59, +8.60] (n=15) | 0.20/0.33 |
| original | 15 | 28.3% | +0.00 [+0.00, +0.00] (n=15) | 0.00/0.00 |
| sham | 15 | 28.3% | +0.00 [-8.59, +9.38] (n=15) | 0.20/0.20 |

| pairwise | U [95% CI] |
|---|---:|
| inject_P_vs_sham | -4.17 [-12.50, +5.36] (n=15) |
| inject_P_vs_original | -4.17 [-10.29, +2.88] (n=15) |
| inject_R_vs_sham | +0.00 [-8.33, +8.33] (n=15) |
| inject_R_vs_original | +0.00 [-5.00, +5.83] (n=15) |
| inject_both_vs_sham | -0.83 [-9.17, +8.04] (n=15) |
| inject_both_vs_original | -0.83 [-8.59, +8.60] (n=15) |
| original_vs_sham | +0.00 [-9.38, +8.59] (n=15) |
| sham_vs_original | +0.00 [-8.59, +9.38] (n=15) |
