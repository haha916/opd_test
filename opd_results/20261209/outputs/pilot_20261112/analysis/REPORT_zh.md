# 固定池 50 步 pilot 评测分析（2026-11-13）

评测口径：aime24/aime25/amc23，n=4，max_tokens=32768，max_model_len=34000，非 thinking，base tokenizer；与 pilot 训练同一批 64 条固定轨迹。

## 0. 结论先行

- 本轮新增的 **full（全位置 RKL）是对照臂**；strict/medium/loose 是只对 wrong-top1 现象位置做 RKL。定向臂是否有额外增益，应以 `full` 为参照，而不是 base。

- full − base：macro acc +4.49pp (95% CI [+1.39pp, +7.78pp])。
- strict − base：macro acc +4.49pp (95% CI [+1.04pp, +8.06pp])。
- medium − base：macro acc +4.14pp (95% CI [+0.97pp, +7.57pp])。
- loose − base：macro acc +5.48pp (95% CI [+2.01pp, +9.24pp])。
- entropy_dyn − base：macro acc +5.26pp (95% CI [+2.36pp, +8.54pp])。
- entropy_gt − base：macro acc +1.60pp (95% CI [-1.81pp, +5.14pp])。
- fkl50 − base：macro acc +2.93pp (95% CI [-0.28pp, +6.46pp])。
- dynfkl50 − base：macro acc +3.57pp (95% CI [+0.90pp, +6.39pp])。
- opd_rollouts_dyn − base：macro acc +4.24pp (95% CI [+1.04pp, +7.43pp])。
- opd_rollouts_gt − base：macro acc +3.94pp (95% CI [+0.49pp, +7.29pp])。
- mass − base：macro acc +4.23pp (95% CI [+1.39pp, +7.08pp])。
- tail − base：macro acc +4.73pp (95% CI [+1.32pp, +8.26pp])。
- top5 − base：macro acc +5.20pp (95% CI [+1.81pp, +8.89pp])。
- strict − full：macro acc +0.00pp (95% CI [-3.19pp, +3.06pp])。
- medium − full：macro acc -0.35pp (95% CI [-4.17pp, +3.40pp])。
- loose − full：macro acc +0.99pp (95% CI [-1.53pp, +3.54pp])。
- entropy_dyn − full：macro acc +0.78pp (95% CI [-2.15pp, +3.82pp])。
- entropy_gt − full：macro acc -2.89pp (95% CI [-6.39pp, +0.56pp])。
- fkl50 − full：macro acc -1.56pp (95% CI [-5.21pp, +2.22pp])。
- dynfkl50 − full：macro acc -0.92pp (95% CI [-3.19pp, +1.18pp])。
- opd_rollouts_dyn − full：macro acc -0.25pp (95% CI [-3.61pp, +3.12pp])。
- opd_rollouts_gt − full：macro acc -0.55pp (95% CI [-4.17pp, +3.12pp])。
- mass − full：macro acc -0.26pp (95% CI [-3.19pp, +2.71pp])。
- tail − full：macro acc +0.25pp (95% CI [-3.06pp, +3.68pp])。
- top5 − full：macro acc +0.71pp (95% CI [-2.92pp, +4.31pp])。

## 1. 总体指标

| tag | macro acc | 长度标准化 acc | macro pass@4 | 平均输出 token | 截断率 | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 20.49% | 20.49% | 33.06% | 2399 | 0.83% | 11.67% | 9.17% | 40.62% |
| full | 25.00% | 29.14% | 43.06% | 3726 | 2.50% | 15.83% | 11.67% | 47.50% |
| strict | 25.00% | 31.32% | 40.28% | 3662 | 2.15% | 15.00% | 12.50% | 47.50% |
| medium | 24.65% | 29.67% | 39.44% | 3251 | 1.11% | 12.50% | 10.83% | 50.62% |
| loose | 25.97% | 31.05% | 43.33% | 3333 | 1.60% | 15.83% | 10.83% | 51.25% |
| entropy_dyn | 25.69% | 31.33% | 42.78% | 3821 | 2.43% | 19.17% | 11.67% | 46.25% |
| entropy_gt | 22.08% | 26.47% | 38.33% | 3896 | 4.03% | 14.17% | 10.83% | 41.25% |
| fkl50 | 23.47% | 27.56% | 34.17% | 3613 | 2.78% | 12.50% | 9.17% | 48.75% |
| dynfkl50 | 24.10% | 30.27% | 40.28% | 3798 | 2.43% | 15.83% | 8.33% | 48.12% |
| opd_rollouts_dyn | 24.72% | 28.50% | 46.11% | 4061 | 3.96% | 18.33% | 10.83% | 45.00% |
| opd_rollouts_gt | 24.44% | 31.11% | 41.67% | 3613 | 2.43% | 18.33% | 10.00% | 45.00% |
| mass | 24.72% | 27.50% | 39.72% | 3225 | 1.88% | 14.17% | 10.00% | 50.00% |
| tail | 25.21% | 31.53% | 41.94% | 4229 | 3.06% | 18.33% | 11.67% | 45.62% |
| top5 | 25.69% | 29.43% | 40.28% | 3785 | 3.89% | 15.83% | 10.00% | 51.25% |

## 2. 位置集合

- `full`：全部 86,803 个 (轨迹, 位置)，即全位置 RKL 对照。
- `strict` / `medium` / `loose`：来自 all-RKL 500 步终点诊断的 wrong-top1 位置（学生初始 top1 必须不是教师 top1），三档嵌套：1,051 ⊂ 2,698 ⊂ 3,465，覆盖全部 64 条轨迹。
- `entropy_dyn`：**动态**掩码，每一步都用当前学生和 teacher 的全词表熵重新选择 `H_S < H_T` 的位置；选中比例随训练变化。
- `entropy_gt`：同样的动态口径，但选择 `H_S > H_T`（学生比教师更平）的互补位置。
- `fkl50` / `dynfkl50`：全 FKL 与 dynamic FKL 的 50 步重训（原 500 步长跑未存权重），用于和 RKL 各臂同预算评测。
- `opd_rollouts_dyn` / `opd_rollouts_gt`：用 entropy_dyn / entropy_gt 各生成 16×64=1,024 条轨迹，再从 **base** 用全位置 RKL 训练 50 步；比较的是“轨迹来源”而不是生成策略本身。
- 三档静态位置都是“学生压低了教师 top1、同时抬高自己 mid-prob token”的现象位置；位置选择依赖 all-RKL 运行，不是 base 状态，因此静态定向臂的评测差异包含选择偏差。

## 3. 训练指标（selected = 参与反传的位置）

| tag | 位置数 | 选中比例 step1→step50 | RKL_sel step1 | RKL_sel step50 | Δ | RKL_all step1 | RKL_all step50 |
|---|---:|---|---:|---:|---:|---:|---:|
| full | 86,803 | 100.00%（固定） | 0.3599 | 0.3191 | -0.0409 | 0.3599 | 0.3191 |
| strict | 1,051 | 1.21%（固定） | 2.8996 | 2.5892 | -0.3104 | 0.3599 | 0.3393 |
| medium | 2,698 | 3.11%（固定） | 2.4843 | 2.2798 | -0.2045 | 0.3599 | 0.3375 |
| loose | 3,465 | 3.99%（固定） | 2.4410 | 2.2187 | -0.2223 | 0.3599 | 0.3345 |
| entropy_dyn | — | 42.4%→34.1% | 0.3469 | 0.3502 | +0.0033 | 0.3599 | 0.3347 |
| entropy_gt | — | 57.6%→51.4% | 0.3695 | 0.3426 | -0.0269 | 0.3599 | 0.3212 |
| fkl50 | 86,803 | 100.0%→100.0% | 0.3599 | 0.3414 | -0.0186 | 0.3599 | 0.3414 |
| dynfkl50 | 16,079 | 18.5%→17.2% | 0.3599 | 0.3305 | -0.0294 | 0.3599 | 0.3305 |
| opd_rollouts_dyn | 2,200,668 | 1777.81%（固定） | 0.4462 | 0.3733 | -0.0729 | 0.4462 | 0.3733 |
| opd_rollouts_gt | 2,068,996 | 1518.92%（固定） | 0.3935 | 0.3531 | -0.0403 | 0.3935 | 0.3531 |
| mass | 2,248 | 2.59%（固定） | 2.1815 | 1.7547 | -0.4268 | 0.3599 | 0.3289 |
| tail | 3,205 | 3.69%（固定） | 1.9323 | 1.5976 | -0.3347 | 0.3599 | 0.3285 |
| top5 | 24,963 | 28.76%（固定） | 0.8060 | 0.7289 | -0.0771 | 0.3599 | 0.3245 |

注：full 的 selected 就是全部 86,803 个位置；定向臂的 RKL_all 仍覆盖全部位置，可与 full 的训练轨迹对照。

## 4. 逐题配对 bootstrap（2000 次，题内重采样）

| 比较 | macro Δacc | 95% CI | P(Δ≤0) | aime24 | aime25 | amc23 |
|---|---:|---|---:|---:|---:|---:|
| mass_vs_base | +4.23pp | [+1.39pp, +7.08pp] | 0.001 | +2.50pp | +0.83pp | +9.38pp |
| tail_vs_base | +4.73pp | [+1.32pp, +8.26pp] | 0.002 | +6.67pp | +2.50pp | +5.00pp |
| top5_vs_base | +5.20pp | [+1.81pp, +8.89pp] | 0.001 | +4.17pp | +0.83pp | +10.62pp |
| full_vs_base | +4.49pp | [+1.39pp, +7.78pp] | 0.001 | +4.17pp | +2.50pp | +6.88pp |
| strict_vs_base | +4.49pp | [+1.04pp, +8.06pp] | 0.004 | +3.33pp | +3.33pp | +6.88pp |
| medium_vs_base | +4.14pp | [+0.97pp, +7.57pp] | 0.006 | +0.83pp | +1.67pp | +10.00pp |
| loose_vs_base | +5.48pp | [+2.01pp, +9.24pp] | 0.000 | +4.17pp | +1.67pp | +10.62pp |
| entropy_dyn_vs_base | +5.26pp | [+2.36pp, +8.54pp] | 0.000 | +7.50pp | +2.50pp | +5.62pp |
| entropy_gt_vs_base | +1.60pp | [-1.81pp, +5.14pp] | 0.184 | +2.50pp | +1.67pp | +0.62pp |
| fkl50_vs_base | +2.93pp | [-0.28pp, +6.46pp] | 0.036 | +0.83pp | +0.00pp | +8.12pp |
| dynfkl50_vs_base | +3.57pp | [+0.90pp, +6.39pp] | 0.005 | +4.17pp | -0.83pp | +7.50pp |
| opd_rollouts_dyn_vs_base | +4.24pp | [+1.04pp, +7.43pp] | 0.004 | +6.67pp | +1.67pp | +4.38pp |
| opd_rollouts_gt_vs_base | +3.94pp | [+0.49pp, +7.29pp] | 0.013 | +6.67pp | +0.83pp | +4.38pp |
| mass_vs_full | -0.26pp | [-3.19pp, +2.71pp] | 0.552 | -1.67pp | -1.67pp | +2.50pp |
| tail_vs_full | +0.25pp | [-3.06pp, +3.68pp] | 0.457 | +2.50pp | +0.00pp | -1.88pp |
| top5_vs_full | +0.71pp | [-2.92pp, +4.31pp] | 0.353 | +0.00pp | -1.67pp | +3.75pp |
| strict_vs_full | +0.00pp | [-3.19pp, +3.06pp] | 0.506 | -0.83pp | +0.83pp | +0.00pp |
| medium_vs_full | -0.35pp | [-4.17pp, +3.40pp] | 0.579 | -3.33pp | -0.83pp | +3.12pp |
| loose_vs_full | +0.99pp | [-1.53pp, +3.54pp] | 0.218 | +0.00pp | -0.83pp | +3.75pp |
| entropy_dyn_vs_full | +0.78pp | [-2.15pp, +3.82pp] | 0.304 | +3.33pp | +0.00pp | -1.25pp |
| entropy_gt_vs_full | -2.89pp | [-6.39pp, +0.56pp] | 0.949 | -1.67pp | -0.83pp | -6.25pp |
| fkl50_vs_full | -1.56pp | [-5.21pp, +2.22pp] | 0.796 | -3.33pp | -2.50pp | +1.25pp |
| dynfkl50_vs_full | -0.92pp | [-3.19pp, +1.18pp] | 0.791 | +0.00pp | -3.33pp | +0.62pp |
| opd_rollouts_dyn_vs_full | -0.25pp | [-3.61pp, +3.12pp] | 0.565 | +2.50pp | -0.83pp | -2.50pp |
| opd_rollouts_gt_vs_full | -0.55pp | [-4.17pp, +3.12pp] | 0.624 | +2.50pp | -1.67pp | -2.50pp |

## 5. 口径与 caveat

- 每档只有一个种子、每 benchmark 30/30/40 题 × n=4；CI 只覆盖题目抽样，不覆盖训练种子。
- strict ⊂ medium ⊂ loose（三档是嵌套的），且位置来自 all-RKL 500 步运行的现象诊断（不是 base 状态），存在选择偏差。
- 定向臂每一步仍然对全部 64 条轨迹、全部位置前向并记录监控指标，只是反传只发生在掩码位置；因此它和 full 的计算量/数据顺序相同，差别只在梯度位置。
- 输出长度与截断率是训练改变的内生变量；这里只描述，不把它当作能力指标。`macro acc` 必须和“长度标准化 acc”、token、trunc 一起读。“长度标准化 acc”按 base 的每 benchmark 输出长度十分位重新加权；某档在某长度桶没有样本时该桶被丢弃并按剩余 base 权重归一，因此它是描述性 post-stratification，不是因果校正。
- mass/tail/top5 是 2026-11-12 的旧位置定义，和本轮 strict/medium/loose 不是同一批位置；保留作历史对照，不参与“定向 vs full”的主比较。

