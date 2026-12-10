# Prompt-disjoint held-out re-evaluation (fkl_rkl_dom, step 0200)

旧 held-out 集（selected_repl64）与固定池训练共用 16 个 query，query 级有污染；以下两个新集合的题目均未出现在训练中。

- repl64（旧，同 16 个训练 query）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/tasks/fkl_rkl_dom_20261201/selected_repl_64.json', 'n_traj': 64, 'n_positions': 122159, 'overlap_with_training_selected_64': 0} · 64 traj · 122,159 pos
- restdisjoint16（新，train_rest 未见过的问题）: {'selected': '/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_restdisjoint_fkldom20261210/selected_64.json', 'n_traj': 64, 'n_positions': 109235, 'overlap_with_training_selected_64': 0} · 64 traj · 109,235 pos
- bench-student（新，aime24/25+amc23 题, base 学生轨迹）: teacher_eval · 400 traj · 779,290 pos
- teacher-eval（参照,同题 teacher 轨迹）: （缺文件）

### repl64（旧，query 有污染）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| fkldom_rkl | +28.5% | +48.5% | +28.0% |
| fkldom_fkl | +13.5% | +56.5% | +25.7% |
| rkldom_rkl | +17.2% | -74.2% | -3.5% |
| rkldom_fkl | +29.2% | +4.4% | +15.5% |

### restdisjoint16（新，未见问题, in-distribution）

| arm | RKL red. | FKL red. | JSD red. |
|---|---:|---:|---:|
| base | +0.0% | +0.0% | +0.0% |
| fkldom_rkl | +20.4% | +40.9% | +20.6% |
| fkldom_fkl | +2.3% | +49.1% | +16.7% |
| rkldom_rkl | +10.3% | -88.3% | -9.9% |
| rkldom_fkl | +21.6% | -4.3% | +9.7% |

### bench-student（新，aime24/25+amc23, 未见问题）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | +0.0% | +0.0% |
| fkldom_rkl | +22.4% | +39.8% |
| fkldom_fkl | +5.5% | +48.1% |
| rkldom_rkl | +10.8% | -87.9% |
| rkldom_fkl | +22.1% | -2.5% |

### teacher-eval（参照，teacher 轨迹）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| base | — | — |
| fkldom_rkl | — | — |
| fkldom_fkl | — | — |
| rkldom_rkl | — | — |
| rkldom_fkl | — | — |
