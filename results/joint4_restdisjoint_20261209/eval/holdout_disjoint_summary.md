# Prompt-disjoint held-out re-evaluation (bal_joint4, step 0200)

旧 held-out 集（selected_repl64）与固定池训练共用 16 个 query，query 级有污染；以下两个新集合的题目均未出现在训练中。

- repl64（旧，同 16 个训练 query）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/tasks/joint4_paired_20261129/selected_repl_64.json', 'n_traj': 64, 'n_positions': 122159, 'overlap_with_training_selected_64': 0} · 64 traj · 122,159 pos
- restdisjoint16（新，train_rest 未见过的问题）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_restdisjoint_20261209/selected_64.json', 'n_traj': 64, 'n_positions': 121394, 'overlap_with_training_selected_64': 0} · 64 traj · 121,394 pos
- bench-student（新，aime24/25+amc23 题, base 学生轨迹）: teacher_eval · 400 traj · 781,762 pos
- teacher-eval（参照,同题 teacher 轨迹）: teacher_eval · 400 traj · 2,204,546 pos

### repl64（旧，query 有污染）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| hh_rkl | +30.2% | +30.7% | +23.2% |
| hh_fkl | +27.7% | +43.8% | +26.3% |
| hl_rkl | +25.9% | +5.3% | +14.1% |
| hl_fkl | +27.6% | +33.0% | +22.3% |
| lh_rkl | +28.5% | +39.5% | +24.8% |
| lh_fkl | +24.7% | +47.7% | +26.1% |
| ll_rkl | +27.5% | +25.7% | +19.7% |
| ll_fkl | +26.7% | +43.9% | +25.1% |

### restdisjoint16（新，未见问题, in-distribution）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| hh_rkl | +25.7% | +22.7% | +18.1% |
| hh_fkl | +22.6% | +36.3% | +20.5% |
| hl_rkl | +22.0% | -2.9% | +10.1% |
| hl_fkl | +23.4% | +26.0% | +17.9% |
| lh_rkl | +23.6% | +32.5% | +19.7% |
| lh_fkl | +19.2% | +40.8% | +20.4% |
| ll_rkl | +23.2% | +17.2% | +15.2% |
| ll_fkl | +21.8% | +35.7% | +19.9% |

### bench-student（新，aime24/25+amc23, 未见问题）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| hh_rkl | +24.0% | +20.6% |
| hh_fkl | +21.0% | +34.8% |
| hl_rkl | +20.2% | -5.3% |
| hl_fkl | +21.8% | +24.9% |
| lh_rkl | +21.8% | +30.3% |
| lh_fkl | +17.8% | +39.1% |
| ll_rkl | +21.7% | +15.2% |
| ll_fkl | +20.2% | +34.5% |

### teacher-eval（参照，teacher 轨迹）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| hh_rkl | +8.0% | -3.8% |
| hh_fkl | -0.2% | +6.4% |
| hl_rkl | +12.5% | -24.7% |
| hl_fkl | +6.1% | +0.7% |
| lh_rkl | +1.6% | +0.9% |
| lh_fkl | -6.5% | +8.6% |
| ll_rkl | +6.1% | -10.7% |
| ll_fkl | -2.1% | +4.5% |
