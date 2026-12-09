# Dynamic asym top-10% arm, lr=3e-6, 200 steps

## 协议

- 每个 step 用当前学生/教师 full-vocab 分布算
  `covT_S(5%) = Σ p_T·1[p_S>5%]`、`covS_T(5%) = Σ p_S·1[p_T>5%]`、`asym = covT_S − covS_T`；
- 选当前 asym 最大的 **10%（8,680 / 86,803）** 位置做 RKL；mask 每步重算。
- 固定 64 轨迹，lr 3e-6、wd 0.01、bs 64、grad clip 1.0、seed 0，200 步；评测 aime24/25/amc23，n=4、32k、非 thinking、base tokenizer；评测后删权重。

## 训练

- step1：选中 8,680（10.0%）；`rkl_sel=1.5916`，`rkl_all=0.3599`，`fkl_all=0.4241`。
- step200：`rkl_sel=0.1793`（**−88.7%**），`rkl_all=0.1422`（**−60.5%**），`fkl_all=0.4355`（**+2.7%，变差**）。
- 选中集合固定为 top10%，成员每步按当前 asym 重算。

## 评测（step_0200）

| benchmark | acc | pass@4 | boxed | trunc | avg tokens | eval time |
|---|---:|---:|---:|---:|---:|---:|
| aime24 | 40.00% | 56.67% | 84.2% | 24.2% | 17,282 | 3,066s |
| aime25 | 30.83% | 43.33% | 82.5% | 22.5% | 16,321 | 2,932s |
| amc23 | 75.00% | 87.50% | 93.8% | 6.9% | 7,598 | 1,573s |
| **macro** | **48.61%** | **62.50%** | | | | |

## 对比

| 训练 | macro acc | pass@4 |
|---|---:|---:|
| highkl_dyn RKL>0.2 | **54.10%** | **73.61%** |
| allpos dyn FKL | 50.76% | 69.72% |
| entropy lr3e-6 | 50.00% | 68.61% |
| **dyn_asym_top10** | **48.61%** | **62.50%** |
| full OPD 最好（step40） | 47.71% | 64.17% |
| 全位置 RKL 200（lr1e-6） | 34.58% | 55.56% |

读法：

- 选中位置的 RKL 降了 **88.7%**、全局 RKL 降 **60.5%**，但 benchmark 只有 48.61/62.50，低于 highkl/allpos/entropy；acc 略高于 full OPD step40，但 pass 明显更低。
- 关键信号：**全局 FKL 反而变差 +2.7%**（0.4241→0.4355）。asym top10 是“学生已覆盖教师、有多余质量可搬”的易修位置，RKL 可以降得很猛，但只优化这一方向会让 FKL/覆盖变差，能力没有同步上来。
- 这是“局部 RKL 降幅 ≠ 能力”的典型例子；也说明之前 JSD/FKL 监控的价值：如果只看选中 RKL，会严重高估这个臂。
- 单次 200 步、n=4；aime24/25 trunc 仍高（24.2%/22.5%），长度 ~17k。

产物：`outputs/dyn_asym_top10_lr3e6_20261117/{eval/all_summary.json,result.json}`；日志 `outputs/logs/dyn_asym_top10_lr3e6_20261117/`。
