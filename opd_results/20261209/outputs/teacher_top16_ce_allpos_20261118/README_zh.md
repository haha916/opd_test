# Teacher top-16 soft CE, all positions, lr=3e-6, 200 steps (T=1.0, top_p=1.0)

## 协议

- 固定 64 轨迹、全部 86,803 个 response 位置。
- 每个位置取教师 top-16 token，把教师概率在这 16 个 token 上重新归一化作为软标签：
  \[
  \mathcal{L}=-\sum_{v\in\mathrm{Top16}(p_T)}\bar p_T(v)\log p_S(v|s_t).
  \]
- lr 3e-6、wd 0.01、bs 64、grad clip 1.0、seed 0；200 步。
- 评测：aime24/aime25/amc23，n=4、32k、非 thinking、base tokenizer，**T=1.0、top_p=1.0、top_k=-1**；held-out RKL/FKL/JSD；训练池 checkpoint logp。
- **权重保留**：`train/step_0200`。

## 训练状态

- `mean_train_loss_selected`（CE）0.6031→0.3145。
- `rkl_all` 0.3599→0.1249（**−65.3%**）。
- `fkl_all` 0.4241→0.0846（**−80.0%**）。

## 评测结果（step_0200，T=1.0/top_p=1.0/top_k=-1）

| benchmark | acc | pass@4 | boxed | trunc | avg tokens |
|---|---:|---:|---:|---:|---:|
| aime24 | **48.33%** | **76.67%** | 77.5% | 24.2% | 17,101 |
| aime25 | **31.67%** | **46.67%** | 83.3% | 19.2% | 17,054 |
| amc23 | **80.00%** | **95.00%** | 95.6% | 5.0% | 8,385 |
| **macro** | **53.33%** | **72.78%** | | | |

## held-out

base RKL 0.3559 / FKL 0.4351 / JSD 0.05237 → 本臂：
**RKL 0.2182（−38.7%）/ FKL 0.1682（−61.3%）/ JSD 0.03217（−38.6%）**。

训练池是 RKL −65.3% / FKL −80.0%，held-out 明显缩水。

## 对比（T=1.0/1.0/1）

| 训练 | macro acc | pass@4 | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|---:|
| FKL 全位置 | **57.15%** | 69.72% | 50.83/70.00 | 35.00/46.67 | 85.63/92.50 |
| EOPD | 54.72% | 71.67% | 50.83/73.33 | 30.83/46.67 | 82.50/95.00 |
| **Teacher top-16 CE（本臂）** | 53.33% | **72.78%** | 48.33/76.67 | 31.67/46.67 | 80.00/95.00 |
| dynrkl02_extra_fkl5 | 52.01% | 70.83% | 46.67/66.67 | 32.50/53.33 | 76.88/92.50 |

## 读法

- **pass@4 72.78% 是 T=1.0 臂里最高**（FKL 69.72、EOPD 71.67、新臂 70.83）；macro acc 53.33%，低于 FKL/EOPD，高于新臂。
- aime24 pass **76.67%** 最高；aime25 31.67/46.67 与 EOPD 接近；amc23 80.00/95.00。
- 训练上 FKL 降 80%、RKL 只降 65%，是偏 mode-covering 的软 top-16 目标；held-out 也是 FKL −61.3% > RKL −38.7%。
- held-out JSD −38.6%，与 FKL 臂（−38.4%）几乎一样，略低于新臂（−40.2%）。
- 单次 200 步、n=4，建议复评。

产物：`eval/all_summary.json`、`result.json`、`eval/holdout_kl.json`、`train/checkpoint_logp/`、`WEIGHTS_KEPT.txt`；权重保留在 `train/step_0200`。
