# All-position dynamic FKL/RKL, lr=3e-6, 200 steps

## 协议

- 全 86,803 个位置；每个 step、每个位置按当前分布判断：存在教师 token `p_T>1%` 且学生 `p_S<1%` 时用 FKL，否则用 RKL。
- 固定 64 轨迹，lr 3e-6、wd 0.01、bs 64、grad clip 1.0、seed 0，200 步；最后保存 `step_0200`。
- 评测 aime24/aime25/amc23，n=4、32k、非 thinking、base tokenizer；评测成功后删权重。

## 训练

- step1：`rkl_all=0.3599`，`fkl_all=0.4241`。
- step200：`rkl_all=0.0931`（**−74.1%**），`fkl_all=0.0924`（**−78.2%**），`loss_sel=0.0985`。
- 全位置、无位置筛选；FKL/RKL 切换是动态的。

## 评测（step_0200）

| benchmark | acc | pass@4 | boxed | trunc | avg tokens |
|---|---:|---:|---:|---:|---:|
| aime24 | 38.33% | 63.33% | 70.8% | 34.2% | 18,805 |
| aime25 | 33.33% | 53.33% | 80.0% | 22.5% | 18,692 |
| amc23 | 80.63% | 92.50% | 93.8% | 6.3% | 8,046 |
| **macro** | **50.76%** | **69.72%** | | | |

## 对比

| 训练 | macro acc | pass@4 | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|---:|
| highkl_dyn RKL>0.2, lr3e-6 | **54.10%** | **73.61%** | 49.17/66.67 | 35.00/56.67 | 78.13/97.50 |
| **allpos dyn FKL, lr3e-6** | **50.76%** | **69.72%** | 38.33/63.33 | 33.33/53.33 | 80.63/92.50 |
| entropy_dyn lr3e-6, step270 | 50.00% | 68.61% | 38.33/63.33 | 34.17/50.00 | 77.50/92.50 |
| full OPD step40（原 lr1e-6） | 47.71% | 64.17% | 39.17/66.67 | 23.33/33.33 | 80.63/92.50 |
| 全位置 RKL 200（lr1e-6） | 34.58% | 55.56% | 25.00/46.67 | 20.00/40.00 | 58.75/80.00 |

读法：

- 比同固定池全位置 RKL 200（lr1e-6）高 **+16.2pp acc / +14.2pp pass**；比原始 full OPD 最好点高 +3.0pp acc / +5.6pp pass。
- 比 highkl 低 **−3.34pp acc / −3.89pp pass**；主要差在 aime24（38.33 vs 49.17）；amc23 反而更高（80.63 vs 78.13）。
- 与 entropy lr3e-6 基本同档：acc +0.76pp、pass +1.11pp；aime25/amc23 略好，aime24 持平。
- aime24/25 trunc 仍高（34.2%/22.5%）、长度 ~18.8k；单次 200 步、n=4，建议复评。

产物：`outputs/allpos_dynfkl_200_20261117/{eval/all_summary.json,result.json}`；日志 `outputs/logs/allpos_dynfkl_200_20261117/`。
