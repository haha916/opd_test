# JSD / RKL / FKL 降幅与 benchmark 的关系（7 个窄臂）

数据：每个臂在自己的 selected 位置上，用 step1 union 教师 log-prob 和 step200 checkpoint 的 student log-prob 算 union JSD；RKL 用 checkpoint_rkl；FKL 用训练 metrics 的 `mean_fkl_selected`；benchmark 为 aime24/25/amc23 macro（n=4）。JSD 为相对降幅 `(JSD1-JSD200)/JSD1`。

| 臂 | n | JSD1 | JSD200 | JSD 相对降幅 | RKL 相对降幅 | FKL 相对降幅 | macro acc | pass@4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SR（stuck only） | 1,962 | 0.4035 | 0.3510 | 13.0% | 16.0% | 18.4% | 20.3% | 34.7% |
| SF（stuck + dyn FKL） | 1,962 | 0.4035 | 0.3495 | 13.4% | 9.5% | **42.7%** | 24.9% | 39.7% |
| GT（stuck + twin） | 3,025 | 0.3945 | 0.3302 | 16.3% | 18.9% | 33.0% | 31.7% | 47.8% |
| CT（context twin） | 3,038 | 0.3930 | 0.3271 | 16.8% | 20.0% | 33.1% | 31.2% | 42.5% |
| bb3600（broad_broad 3,600） | 3,600 | 0.2248 | 0.1746 | 22.3% | 34.5% | 24.7% | 33.8% | 51.9% |
| partial-cov | 3,250 | 0.2771 | 0.1563 | 43.6% | 55.4% | 53.9% | 36.8% | 53.6% |
| balanced | 3,435 | 0.2949 | 0.1529 | **48.2%** | 55.7% | 58.8% | 36.7% | 56.1% |

Spearman（7 个臂）：

| 指标 | vs macro acc | vs pass@4 |
|---|---:|---:|
| **JSD 相对降幅** | **+0.929** | **+0.964** |
| RKL 相对降幅 | +0.893 | +0.929 |
| FKL 相对降幅 | +0.607 | +0.643 |

读法：

- FKL 相对降幅和 benchmark 的排序最差：SF 的 FKL 降了 42.7%，但 acc 只有 24.9%；bb3600 的 FKL 只降 24.7%，acc 却有 33.8%。FKL 单独不能代表最终得分。
- JSD 明显比 FKL 更贴合：SF 的 JSD 只降 13.4%，正确地把它排在 SR（13.0%、acc 20.3）附近，而不是靠近 CT/balanced；balanced/partial-cov 的 JSD 降 48.2%/43.6%，benchmark 也最高。
- RKL 也还不错（+0.893/+0.929），但 SF/SR 出现反转：SF 的 RKL 只降 9.5%，低于 SR 的 16.0%，但 SF 的 acc 更高；JSD 把这个反转修正了（SF 13.4% > SR 13.0%）。
- JSD 是 symmetric divergence，同时惩罚“教师有、学生没有”（FKL 方向）和“学生有、教师没有”（RKL 方向）；一个方向改善、另一个方向恶化时，JSD 不会虚高。SF 正是 FKL 大幅改善、RKL 变差，JSD 只小幅改善，和它有限的 benchmark 提升一致。

注意：

- 这里是 **selected-position JSD**，每个臂的 mask 不同；不是 global JSD。全位置 RKL 的 global JSD 是 0.0511→0.0420（−17.9% at step200），不能直接和这些 selected JSD 混在一起比较。
- n=7 个臂、单次 200 步、n=4 评测；相关性是描述性的，不是因果或验证过的预测器。
- JSD 仍是 token-level 分布指标，不直接测生成/能力；适合作为**监控/选臂**指标，不适合单独作为位置选择分数（位置选择仍看 covT5+covS/asym）。

数据：`arm_jsd_vs_benchmark.json`。
