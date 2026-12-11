# joint4 prompt-disjoint held-out 重评（2026-12-09）

对应提交 f003e96（`heldout-disjoint-20261209` 分支）。结论详情见仓库 `TASKS.md` 的「2026-12-09 · heldout 重评」一节。

## 背景

旧 held-out 集（`selected_repl64.json`，64 traj / 122,159 pos）与固定池训练**共用同样的 16 个 query**（仅轨迹不同），query 级有污染，KL 降幅虚高。按 `colab-deepseek-entropy` 分支 redo 协议（commit a101093）重建两套 prompt 级不相交 heldout，题目均未参与训练：

| 集合 | 构成 | 规模 |
|---|---|---|
| restdisjoint16（新，in-distribution） | train_rest（OPD-5120 补集）16 query × 4 base rollout | 64 traj / 121,394 pos |
| bench-student（新，out-of-distribution） | aime24/25 + amc23 全 100 题 × 4 base rollout | 400 traj / 781,762 pos |
| repl64（旧，query 有污染，仅历史对照） | 与训练共用 16 query，换轨迹 | 64 traj / 122,159 pos |

评估对象：bal_joint4 step_0200，base + 八臂（hh/hl/lh/ll × rkl/fkl）。

## 关键结果

- **污染平均虚高 RKL 4.6pp、FKL 7.6pp**；臂排序不变，hh/lh_fkl 仍领先。
- `hl_rkl` 的 FKL 降幅由 +5.3% 变为 **−2.9%**（bench 上 −5.3%）——旧集上"FKL 不降"实际是"略变差"，之前被污染掩盖。
- restdisjoint16 与 repl64 的 base 绝对 KL 接近（RKL 0.382 vs 0.356），分布偏移不是主因。
- **结论表述今后以 restdisjoint16 / bench-student 为准**；旧 repl64 数字只作历史对照。

### 分象限（阈值 1 nat，`eval/holdout_quadrant_summary.md`）

- 干净集上"同象限最大"结构保持：RKL 臂最大降幅在 HL（hl_rkl +38.3%），FKL 臂最大在 LH（lh_fkl +61.5%），LL 最小（+13–18%）。
- 熵：RKL 臂总体小幅降熵（−0.03~−0.10 nat），HH/HL 降得最多；FKL 臂小幅升熵，LH 升得最多（+0.40~+0.60 nat）；同象限配对（hl_rkl −0.54 vs hl_fkl −0.28）显示 RKL 压熵更强，熵效应集中在训练象限。
- 三个集合象限构成一致（LL ~85%、HH ~7%、HL/LH ~3–4%），集合可比。

## 文件清单

```
data/restdisjoint16/
  queries.json           16 个未见 query（train_rest 采样，禁 5110 个训练 prompt）
  holdout_queries.json   同上，含 messages / prompt_ids 完整字段
  selected_64.json       64 条轨迹的行索引（指向 rollouts.jsonl）
eval/
  holdout_disjoint_summary.md    主汇总：repl64 vs restdisjoint16 vs bench-student 三表
  holdout_restdisjoint.json      restdisjoint16 各臂 RKL/FKL/JSD 原始数值
  holdout_repl64.json            旧污染集各臂数值（对照）
  bench_student_kl.json          bench-student 各臂数值
  holdout_restdisjoint_position_kl.summary.json    restdisjoint16 per-position npz 摘要
  holdout_benchstudent_position_kl.summary.json    bench-student per-position npz 摘要
  holdout_quadrant_summary.md    分象限 RKL/FKL/熵 汇总
  holdout_quadrant_summary.json  同上，机器可读
```

## 未入 git 的大文件（本地 `outputs/`，可复现）

- `outputs/holdout_restdisjoint_20261209/rollouts.jsonl`（998K，64 条 base 学生轨迹）
- `outputs/holdout_bench_student_20261209/`（19M，aime24/25 + amc23 学生轨迹）
- `outputs/bal_joint4_20261129/eval/holdout_restdisjoint_position_kl.npz`（14M）、
  `holdout_benchstudent_position_kl.npz`（88M）、`holdout_position_kl.npz`（10M，旧 repl64）

复现路径：`build_holdout_queries.py`（采题）→ `collect_holdout_rollouts.py`（base 轨迹，与训练同采样协议）→ `run_holdout_restdisjoint_20261209.sh`（一键 collect + eval + summary）→ `summarize_holdout_disjoint.py` / `analyze_holdout_quadrant.py`（汇总表）。
