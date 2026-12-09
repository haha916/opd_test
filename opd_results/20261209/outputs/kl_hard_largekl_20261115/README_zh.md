# 剔除“难修且 RKL1≥0.3”大 KL 位置的 200 步 RKL

- mask：剔除 4,576 个位置（5.27%，承载 full-RKL 500 步剩余 RKL 的 42.8%），在其余 82,227 个位置做 200 步 RKL。
- 评测：macro acc **33.75%**，pass@4 **50.83%**（aime24 27.5 / aime25 15.0 / amc23 58.75）。
- 对照：全 RKL 200 = 34.58% / 55.56%。
- 结果：`eval/all_but_hard_largekl_ge03/all_summary.json`；mask 在 `positions.npz`，汇总在 `mask_summary.json`。

> 2026-11-16 注：`all_but_hard_largekl_ge03/step_0200` 权重已删除以腾出空间；评测结果和 mask 保留。
