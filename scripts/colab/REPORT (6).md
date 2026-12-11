# KL60 analysis

- tau_teacher: 0.01
- tau_student: 0.01
- topk: 20
- train_data: /content/OPSD_OnPolicyDistillation/assets/fixed_pool/train_64.jsonl
- teacher_eval_data: <none>
- holdout_data: /content/OPSD_OnPolicyDistillation/assets/fixed_pool/holdout_64.jsonl
- max_response: 7168
- steps: 60
- delta_pairs: ['fixedfkl:fixedrkl', 'onfkl:onrkl']
- models: {'base': '/content/models/Qwen3-1.7B', 'onfkl': '/content/drive/MyDrive/outputs/Qwen3-1.7B-onfkl60-OPD-forward_kl-teacher-Qwen3-4B-Instruct-2507-lr3e-6-bs16-steps60/global_step_60/actor/huggingface', 'onrkl': '/content/drive/MyDrive/outputs/Qwen3-1.7B-onrkl60-OPD-reverse_kl-teacher-Qwen3-4B-Instruct-2507-lr3e-6-bs16-steps60/global_step_60/actor/huggingface', 'fixedfkl': '/content/drive/MyDrive/outputs/fixedfkl60/train/step_0060', 'fixedrkl': '/content/drive/MyDrive/outputs/fixedrkl60/train/step_0060'}

口径：
- 候选 token：轨迹在该位置的 token `y` 满足 `p_T(y) > tau_T` 且 `p_base(y) < tau_S`。
- 修复判据：`abs`（`p_after >= tau_S`）、`>=50% p_T`（`p_after >= 0.5*p_T`）、`>=90% p_T`（`p_after >= 0.9*p_T`）。
- T = token 等权（所有候选 token 同权池化）；Q = 问题/轨迹等权（先算每条轨迹的修复率，再对轨迹平均）；W = teacher 概率加权（权重 `p_T(y)`）。
- `broken(τ=1%)`：teacher-supported 的观测 token 中，base 覆盖（`p_base >= tau_S`）但训练后 `p_after < tau_S` 的个数。

## 第一部分：off-policy 训练轨迹

- data: /content/OPSD_OnPolicyDistillation/assets/fixed_pool/train_64.jsonl
- trajectories: 64
- tokens: 86803 (response tokens)
- arms: fixedfkl, fixedrkl
- candidates: 90

| method | abs T / Q / W | ≥50% p_T T / Q / W | ≥90% p_T T / Q / W | broken(τ=1%) |
|---|---:|---:|---:|---:|
| fixedfkl | 74.44 / 77.92 / 84.85 | 53.33 / 56.81 / 41.04 | 26.67 / 24.77 / 15.42 | 53 |
| fixedrkl | 36.67 / 35.74 / 61.68 | 23.33 / 22.45 / 31.07 | 8.89 / 9.21 / 14.80 | 242 |
- **fixedfkl − fixedrkl (pp)**: abs: +37.78 / +42.18 / +23.17; ≥50% p_T: +30.00 / +34.35 / +9.97; ≥90% p_T: +17.78 / +15.56 / +0.63.

## held-out 轨迹

- data: /content/OPSD_OnPolicyDistillation/assets/fixed_pool/holdout_64.jsonl
- trajectories: 64
- tokens: 122159 (response tokens)
- arms: onfkl, onrkl, fixedfkl, fixedrkl
- candidates: 99

| method | abs T / Q / W | ≥50% p_T T / Q / W | ≥90% p_T T / Q / W | broken(τ=1%) |
|---|---:|---:|---:|---:|
| onfkl | 79.80 / 80.05 / 91.47 | 54.55 / 56.83 / 29.35 | 41.41 / 42.06 / 19.50 | 143 |
| onrkl | 41.41 / 41.06 / 57.31 | 29.29 / 26.81 / 21.18 | 12.12 / 11.39 / 7.61 | 594 |
| fixedfkl | 81.82 / 84.72 / 90.42 | 50.51 / 52.39 / 20.95 | 32.32 / 37.42 / 9.83 | 63 |
| fixedrkl | 36.36 / 36.90 / 54.59 | 21.21 / 21.16 / 7.34 | 9.09 / 9.46 / 4.84 | 310 |
- **fixedfkl − fixedrkl (pp)**: abs: +45.45 / +47.81 / +35.83; ≥50% p_T: +29.29 / +31.22 / +13.61; ≥90% p_T: +23.23 / +27.96 / +4.99.
- **onfkl − onrkl (pp)**: abs: +38.38 / +38.99 / +34.16; ≥50% p_T: +25.25 / +30.02 / +8.17; ≥90% p_T: +29.29 / +30.67 / +11.88.

## 3. 输出长度、logp、终止行为、有效答案率

| method | length mean (median) | self-logp (H) | no `</think>` | boxed after think | parseable boxed | final boxed | acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1926 (1764) | -0.3191 | 100.00% | 0.00% | 100.00% | 0.00% | 22.22 |
| onfkl | 15291 (14218) | -0.6442 | 97.29% | 2.15% | 88.61% | 2.15% | 46.39 |
| onrkl | 13841 (11926) | -0.2666 | 93.26% | 4.79% | 90.69% | 4.79% | 48.68 |
| fixedfkl | 14649 (13220) | -0.6086 | 89.03% | 10.69% | 92.08% | 10.69% | 51.94 |
| fixedrkl | 11359 (8761) | -0.3128 | 95.14% | 4.31% | 96.60% | 4.31% | 47.29 |

## Per benchmark

### base

| bench | acc | boxed | trunc | stop | len | logp | finish_reason |
|---|---:|---:|---:|---:|---:|---:|---|
| aime24 | 11.67% | 100.00% | 0.00% | 100.00% | 2286 | -0.34567810636274643 | stop:120 |
| aime25 | 10.00% | 100.00% | 0.00% | 100.00% | 2091 | -0.37791896250907464 | stop:120 |
| amc23 | 45.00% | 100.00% | 0.00% | 100.00% | 1401 | -0.23356922797067908 | stop:160 |

### onfkl

| bench | acc | boxed | trunc | stop | len | logp | finish_reason |
|---|---:|---:|---:|---:|---:|---:|---|
| aime24 | 35.00% | 85.00% | 22.50% | 77.50% | 18618 | -0.6643527845080939 | length:27, stop:93 |
| aime25 | 29.17% | 83.33% | 23.33% | 76.67% | 17972 | -0.6891214109768206 | length:28, stop:92 |
| amc23 | 75.00% | 97.50% | 3.12% | 96.88% | 9284 | -0.5791242787776345 | length:5, stop:155 |

### onrkl

| bench | acc | boxed | trunc | stop | len | logp | finish_reason |
|---|---:|---:|---:|---:|---:|---:|---|
| aime24 | 43.33% | 89.17% | 18.33% | 81.67% | 16672 | -0.27953049917164197 | length:22, stop:98 |
| aime25 | 28.33% | 86.67% | 16.67% | 83.33% | 16898 | -0.2917045386135993 | length:20, stop:100 |
| amc23 | 74.38% | 96.25% | 4.38% | 95.62% | 7952 | -0.22858463784123675 | length:7, stop:153 |

### fixedfkl

| bench | acc | boxed | trunc | stop | len | logp | finish_reason |
|---|---:|---:|---:|---:|---:|---:|---|
| aime24 | 43.33% | 87.50% | 15.00% | 85.00% | 17774 | -0.6256630860474695 | length:18, stop:102 |
| aime25 | 32.50% | 90.00% | 10.00% | 90.00% | 17156 | -0.6599450788408239 | length:12, stop:108 |
| amc23 | 80.00% | 98.75% | 1.25% | 98.75% | 9016 | -0.5401204205454915 | length:2, stop:158 |

### fixedrkl

| bench | acc | boxed | trunc | stop | len | logp | finish_reason |
|---|---:|---:|---:|---:|---:|---:|---|
| aime24 | 40.83% | 94.17% | 7.50% | 92.50% | 14683 | -0.3346740012803772 | length:9, stop:111 |
| aime25 | 24.17% | 97.50% | 5.83% | 94.17% | 13280 | -0.3605054325804743 | length:7, stop:113 |
| amc23 | 76.88% | 98.12% | 1.88% | 98.12% | 6115 | -0.24328663195644004 | length:3, stop:157 |
