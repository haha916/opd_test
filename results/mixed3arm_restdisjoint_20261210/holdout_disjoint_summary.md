# Prompt-disjoint held-out re-evaluation (mixed_loss_3arm, step 0200)

旧 held-out 集（selected_repl64）与固定池训练共用 16 个 query，query 级有污染；以下两个新集合的题目均未出现在训练中。本轮重评六臂（benefit / half / lh_rand_s2 / lh_rand_s3 权重已删，不在本轮范围内）。

- repl64（旧，同 16 个训练 query）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/tasks/mixed_loss_3arm_20261202/selected_repl_64.json', 'n_traj': 64, 'n_positions': 122159, 'overlap_with_training_selected_64': 0} · 64 traj · 122,159 pos
- restdisjoint16（新，train_rest 未见过的问题）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_restdisjoint_mixed3arm_20261210/selected_64.json', 'n_traj': 64, 'n_positions': 110976, 'overlap_with_training_selected_64': 0} · 64 traj · 110,976 pos
- bench-student（新，aime24/25+amc23 题, base 学生轨迹）: teacher_eval · 400 traj · 764,736 pos
- teacher-eval（参照,同题 teacher 轨迹）: teacher_eval · 400 traj · 2,204,546 pos

### repl64（旧，query 有污染）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| double_fkl | +26.2% | +43.9% | +25.7% |
| sum_rkl_fkl | +27.9% | +39.9% | +25.0% |
| lh_rand_s1 | +27.5% | +41.7% | +25.5% |
| reverse | +28.8% | +38.8% | +25.0% |
| lh_rule | +27.4% | +41.8% | +25.5% |
| lh_rule_rev | +27.8% | +41.8% | +25.6% |

### restdisjoint16（新，未见问题, in-distribution）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| double_fkl | +19.9% | +37.7% | +19.6% |
| sum_rkl_fkl | +21.5% | +33.0% | +18.8% |
| lh_rand_s1 | +21.2% | +35.5% | +19.4% |
| reverse | +22.1% | +32.1% | +18.8% |
| lh_rule | +21.0% | +35.2% | +19.3% |
| lh_rule_rev | +21.2% | +35.3% | +19.4% |

### bench-student（新，aime24/25+amc23, 未见问题）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| double_fkl | +21.2% | +36.1% |
| sum_rkl_fkl | +22.7% | +31.6% |
| lh_rand_s1 | +22.3% | +33.6% |
| reverse | +23.3% | +30.7% |
| lh_rule | +22.2% | +33.8% |
| lh_rule_rev | +22.5% | +33.9% |

### teacher-eval（参照，teacher 轨迹）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| double_fkl | -2.0% | +5.5% |
| sum_rkl_fkl | +1.4% | +1.5% |
| lh_rand_s1 | +0.4% | +3.5% |
| reverse | +2.8% | +1.0% |
| lh_rule | +0.1% | +3.7% |
| lh_rule_rev | +0.1% | +3.5% |
