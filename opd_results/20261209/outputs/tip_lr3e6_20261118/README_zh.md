# TIP (Soft-OR top 20%), lr=3e-6, 200 steps

## 协议

- 固定 64 轨迹；每个 step 用当前学生熵 \(h_t\) 和 per-token reverse KL \(\delta_t\)；
  batch 内 entropy clip 到 q98，min-max 归一化，Soft-OR
  \(s=\hat h+\hat\delta-\hat h\hat\delta\)，取 top 20% 做 RKL；mask 每步重算。
- lr 3e-6、wd 0.01、bs 64、grad clip 1.0、seed 0；200 步；评测后删权重。
- 评测 aime24/aime25/amc23，n=4、32k、非 thinking、base tokenizer；另有 held-out 固定轨迹 full-vocab RKL/FKL。

## 训练状态

- 选中固定 **17,361 / 86,803 = 20.0%**。
- `rkl_sel` 1.5639→0.2847（**−81.8%**）；`rkl_all` 0.3599→0.0717（**−80.1%**）。
- `fkl_sel` 1.3819→0.4922（−64.4%）；`fkl_all` 0.4241→0.1535（**−63.8%**）。

## 评测结果（step_0200）

| benchmark | acc | pass@4 | boxed | trunc | avg tokens |
|---|---:|---:|---:|---:|---:|
| aime24 | **44.17%** | **63.33%** | 76.7% | 23.3% | 17,249 |
| aime25 | **30.00%** | **46.67%** | 76.7% | 28.3% | 17,685 |
| amc23 | **80.00%** | **90.00%** | 96.3% | 4.4% | 7,655 |
| **macro** | **51.39%** | **66.67%** | | | |

## 对比

| 训练 | macro acc | pass@4 | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|---:|
| highkl_dyn lr3e-6, step200 | **54.10%** | **73.61%** | 49.17/66.67 | 35.00/56.67 | 78.13/97.50 |
| **TIP Soft-OR top20%, step200（本臂）** | **51.39%** | **66.67%** | 44.17/63.33 | 30.00/46.67 | 80.00/90.00 |
| allpos dynamic FKL, step200 | 50.76% | 69.72% | 38.33/63.33 | 33.33/53.33 | — |
| entropy_dyn lr3e-6, step270 | 50.00% | 68.61% | 38.33/63.33 | 34.17/50.00 | 77.50/92.50 |
| dyn asym top10%, step200 | 48.61% | 62.50% | 40.00/56.67 | 30.83/43.33 | 75.00/87.50 |
| highkl + top1 对齐, step200 | 48.13% | 66.11% | 42.50/66.67 | 25.00/36.67 | 76.88/95.00 |
| TA-OPD top5%, step200 | 47.99% | 66.11% | 40.00/60.00 | 28.33/43.33 | 75.63/95.00 |
| full OPD step40（原 lr1e-6） | 47.71% | 64.17% | 39.17/66.67 | 23.33/33.33 | 80.63/92.50 |
| base | 20.49% | 33.06% | — | — | — |

## held-out 固定轨迹（非训练）

`eval/holdout_kl.json`：base RKL 0.3559 / FKL 0.4351 → TIP **RKL 0.1955（−45.1%）/ FKL 0.2726（−37.3%）**。

训练池是 RKL −80.1% / FKL −63.8%，held-out 只有 −45.1% / −37.3%——**训练池明显高估泛化**，RKL 的差距尤其大（35pp）。这和 TA-OPD 的情况一致（训练池 −60.7%/−65.6%，held-out −38.2%/−51.5%）。

## 读法

- macro acc **51.39%**，在目前所有臂里排第二，仅低于 highkl 54.10%；比 allpos/entropy 高约 0.6–1.4pp，比 top1/TA-OPD 高约 3.3–3.4pp。
- pass@4 66.67%，低于 highkl 73.61、allpos 69.72、entropy 68.61；与 top1/TA-OPD 的 66.11 基本持平。
- **amc23 acc 80.00% 是所有臂里最高**，但 pass@4 90.00% 低于 highkl 97.50%、top1/TA-OPD 95.00%——有一些题始终没做出来。
- aime24/25 的 trunc 仍高（23.3%/28.3%），长度 17.2k/17.7k；aime25 的 trunc 是本组最高，拖累了 acc/pass。
- 选中固定 20%，训练池 RKL/FKL 降幅很大，但 held-out 降幅小很多；benchmark 也没有超过 highkl。**局部/训练池的 KL 修复仍然不等于能力**。
- 单次 200 步、n=4 评测，建议复评。

产物：`eval/all_summary.json`、`result.json`、`eval/holdout_kl.json`、日志 `outputs/logs/tip_lr3e6_20261118/`；权重已删。
