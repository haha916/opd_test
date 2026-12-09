# Full-vocab FKL, all positions, lr=3e-6, 200 steps (T=1.0, top_p=1.0)

## 协议

- 固定 64 轨迹、全部 **86,803** 个 response 位置。
- Loss：full-vocab forward KL \(\mathrm{FKL}=\mathrm{KL}(p_T\|p_S)\)，所有位置。
- lr 3e-6、wd 0.01、bs 64、grad clip 1.0、seed 0；200 步。
- 评测：aime24/aime25/amc23，n=4、32k、非 thinking、base tokenizer，**T=1.0、top_p=1.0、top_k=-1**；另有 held-out 固定轨迹 RKL/FKL 和训练池 checkpoint logp。
- **权重保留**：`train/step_0200`。

## 训练状态

- `mean_train_loss_selected`（FKL）0.4241→0.0848（**−80.0%**）。
- `rkl_all` 0.3599→0.1275（**−64.6%**）。
- `fkl_all` 0.4241→0.0848（**−80.0%**）。

## 评测结果（step_0200，T=1.0/top_p=1.0/top_k=-1）

| benchmark | acc | pass@4 | boxed | trunc | avg tokens |
|---|---:|---:|---:|---:|---:|
| aime24 | **50.83%** | **70.00%** | 84.2% | 19.2% | 18,142 |
| aime25 | **35.00%** | **46.67%** | 85.0% | 16.7% | 17,323 |
| amc23 | **85.63%** | **92.50%** | 96.3% | 4.4% | 8,190 |
| **macro** | **57.15%** | **69.72%** | | | |

## held-out 固定轨迹

base RKL 0.3559 / FKL 0.4351 → FKL 臂 **RKL 0.2203（−38.1%）/ FKL 0.1669（−61.6%）**。

训练池是 RKL −64.6% / FKL −80.0%，held-out 只有 −38.1% / −61.6%；训练池仍然高估泛化。

## 对比（注意采样温度）

| 训练 | 评测 | macro acc | pass@4 | aime24 | aime25 | amc23 |
|---|---|---:|---:|---:|---:|---:|
| **FKL allpos 200（本臂）** | **T=1.0/1.0** | **57.15%** | 69.72% | 50.83/70.00 | 35.00/46.67 | 85.63/92.50 |
| EOPD 200 | T=1.0/1.0 | 54.72% | **71.67%** | 50.83/73.33 | 30.83/46.67 | 82.50/95.00 |
| dynrkl02_extra_fkl5 200 | T=1.0/1.0 | 52.01% | 70.83% | 46.67/66.67 | 32.50/53.33 | 76.88/92.50 |
| highkl 200 | T=0.6/0.95 | 54.10% | **73.61%** | 49.17/66.67 | 35.00/56.67 | 78.13/97.50 |
| TIP 200 | T=0.6/0.95 | 51.39% | 66.67% | 44.17/63.33 | 30.00/46.67 | 80.00/90.00 |
| allpos dyn FKL 200 | T=0.6/0.95 | 50.76% | 69.72% | 38.33/63.33 | 33.33/53.33 | — |

## 读法

- **macro acc 57.15%，是目前所有臂最高**；pass@4 69.72%，低于 EOPD 71.67（同 T=1.0）和 highkl 73.61（T=0.6）。
- FKL 是 mode-covering：`fkl_all` −80.0% 比 `rkl_all` −64.6% 降得更多；aime25 acc 35.00 追平 highkl，amc23 acc 85.63 最高，但 pass 92.50 低于 highkl 97.50。
- aime24 50.83/70.00，acc 与 EOPD 相同，pass 低 3.33pp；aime25 pass 46.67 与 EOPD 相同。
- held-out FKL 降 61.6%，比 RKL 的 38.1% 强，符合 FKL 目标；但训练池 FKL −80% 仍明显高估。
- 温度不同不能直接和 highkl/TIP 排名；EOPD 是同 T=1.0 的最近对照，FKL acc 更高、pass 更低。
- 单次 200 步、n=4，建议复评。

产物：`eval/all_summary.json`、`result.json`、`eval/holdout_kl.json`、`train/checkpoint_logp/`、`WEIGHTS_KEPT.txt`；权重保留在 `train/step_0200`。
