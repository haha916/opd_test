# Prompt-disjoint held-out 重评（mass_select 三臂 + sumrf，step 0200）

旧 held-out 集（repl64）与固定池训练共用 16 个 query（query 级污染）；两个新集合的题目均未参与训练。正 = 比 base 更接近 teacher。

- repl64（旧，同 16 训练 query）: /root/autodl-tmp/OPSD_OnPolicyDistillation/tasks/mass_select_20261205/selected_repl_64.json · 64 traj · 122,159 pos
- restdisjoint16（新，train_rest 未见题 × base rollouts）: /root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_restdisjoint_20261209/selected_64.json · 64 traj · 103,774 pos
- bench-student（新，aime24/25+amc23 全 100 题 × base rollouts）: /root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_bench_student_20261209/all_selected.json · 400 traj · 759,486 pos
- teacher-eval（旧参照，teacher 轨迹）: teacher_eval

base 绝对：rkl 0.3560 / fkl 0.4359 / jsd 0.0524（122,159 pos） ｜ base 绝对：rkl 0.3989 / fkl 0.4712 / jsd 0.0585（103,774 pos） ｜ base 绝对：rkl 0.4123 / fkl 0.4863 / jsd 0.0618（759,486 pos）

### repl64（旧，query 有污染）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| mass_hi_rkl（高冲突质量选位+RKL） | +30.7% | +33.6% | +23.9% |
| mass_hi_fkl（高质量选位+FKL） | +26.7% | +47.3% | +26.6% |
| mass_lo_rkl（低质量选位+RKL，权重已删） | +30.2% | +32.0% | +23.2% |
| mass_lo_fkl（低质量选位+FKL） | +28.4% | +46.7% | +27.2% |
| sumrf（sum_rkl_fkl 复训 step_0200） | +27.9% | +39.9% | +25.0% |

### restdisjoint16（新，in-distribution 未见题）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| mass_hi_rkl（高冲突质量选位+RKL） | +23.4% | +24.1% | +16.8% |
| mass_hi_fkl（高质量选位+FKL） | +19.0% | +39.4% | +19.7% |
| mass_lo_fkl（低质量选位+FKL） | +20.1% | +37.5% | +19.6% |
| sumrf（sum_rkl_fkl 复训 step_0200） | +20.8% | +32.3% | +18.3% |

### bench-student（新，off-distribution 未见题）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| mass_hi_rkl（高冲突质量选位+RKL） | +24.8% | +24.7% |
| mass_hi_fkl（高质量选位+FKL） | +20.8% | +39.5% |
| mass_lo_fkl（低质量选位+FKL） | +22.6% | +37.5% |
| sumrf（sum_rkl_fkl 复训 step_0200） | +22.6% | +31.4% |

### teacher-eval（旧参照，teacher 轨迹，仅 mass 臂）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| mass_hi_rkl | +5.7% | -4.3% |
| mass_hi_fkl | -3.7% | +7.7% |
| mass_lo_fkl | -1.5% | +7.6% |
| sumrf | +1.4% | +1.5% |

### sumrf 复训快照（restdisjoint16）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| sumrf0050 | +16.3% | +39.8% | +17.3% |
| sumrf0100 | +21.6% | +36.5% | +19.7% |
| sumrf0150 | +21.3% | +33.2% | +18.7% |

> sumrf = traj_run_sumrf_20261204 复训（与 mixed_loss_3arm sum_rkl_fkl 同配置同种子），旧口径对照取 mixed_loss_3arm/eval 的 sum_rkl_fkl 数字。
