# Gain vs lose entry branches

- states: `/content/drive/MyDrive/outputs/exploration_20261122_v2/recovery_states/states.jsonl` (53 kept)
- examined prefixes: 768

For each state the branch tokens were sampled once at collection time (weight proportional to delta = p_FKL - p_RKL) and then forced under the same continuation model.

Recovery-opportunity rate uses all examined prefixes; the natural contribution scales the conditional contribution by that rate, assuming the kept states are representative of eligible prefixes.

## continuation = fkl

- states with both branches: 53 (30 questions)
- transfer mass per state: mean 1.97%, median 1.61%, p90 3.19%
- acc gain / lose: 32.55% / 29.01%
- **branch effect (gain - lose): +3.12 [-4.17, +11.04] (n_q=30) pp**
- **contribution m*delta (per recovery prefix): +0.06 [-0.13, +0.33] (n_q=30) pp**
- **natural-frequency contribution (per examined prefix): +0.01 [-0.02, +0.07] (n_q=30) pp**

- recovery opportunity rate: 11.67% [9.44, 14.03] per examined prefix

## continuation = rkl

- states with both branches: 53 (30 questions)
- transfer mass per state: mean 1.97%, median 1.61%, p90 3.19%
- acc gain / lose: 31.37% / 38.68%
- **branch effect (gain - lose): -6.46 [-18.55, +4.38] (n_q=30) pp**
- **contribution m*delta (per recovery prefix): -0.01 [-0.21, +0.21] (n_q=30) pp**
- **natural-frequency contribution (per examined prefix): -0.01 [-0.03, +0.02] (n_q=30) pp**

- recovery opportunity rate: 11.67% [9.44, 14.03] per examined prefix

## Paired model comparison (same states and tokens)

### fkl_vs_rkl
- states: 53
- delta difference: +9.58 [-4.58, +26.88] (n_q=30) pp
- contribution difference: +0.07 [-0.23, +0.41] (n_q=30) pp
