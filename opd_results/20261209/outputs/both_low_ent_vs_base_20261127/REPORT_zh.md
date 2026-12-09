# 双低熵（H_S<1, H_T<1）大 RKL 位置：RKL vs FKL

目标区域 T：H_S<1.0、H_T<1.0、RKL₁>0.2，共 9,402 个位置。两个 arm 分别在相同位置做 RKL / FKL，200 步，lr=3e-6，batch=64，seed=0。

## 0. 区域

| 项目 | 数值 |
|---|---:|
| 训练池位置数 | 86,803 |
| T 位置数 / 占池 | 9,402 / 10.83% |
| T 的 H_S / H_T 均值 | 0.445 / 0.405 |
| T 的 RKL₁ 均值 / 中位数 | 1.534 / 0.709 |
| T 占全池 RKL 份额 | 46.2% |
| T 覆盖轨迹数 | 64/64 |
| 非选中补集 | 77,401 |
| 补集 RKL>0.2 / RKL≤0.2 | 9,619 / 67,782 |
| 与 broad_broad / broad_sharp / sharp_broad / sharp_sharp | 1,522 / 2,787 / 2,617 / 2,476 |

## 1. 训练池：选中 / 补集 / 全局（训练日志）

| arm | 选中 n | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | 补集 FKL | 全局 FKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| RKL arm | 9,402 | +87.9% | +26.8% | +55.0% | +63.6% | +15.3% | +34.8% |
| FKL arm | 9,402 | +95.0% | +26.2% | +57.9% | +96.6% | +50.1% | +68.9% |

## 2. 训练池：逐位置全词表 RKL/FKL（降幅相对 base）

### 2a. 选中与补集总体

| 分组 | n | base RKL | base FKL | RKL-arm RKL | RKL-arm FKL | FKL-arm RKL | FKL-arm FKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| T（选中：H_S<1,H_T<1,RKL>0.2） | 9,402 | 1.5341 | 1.5778 | +88.0% | +63.7% | +95.0% | +96.7% |
| 补集（全部非选中） | 77,401 | 0.2173 | 0.2840 | +26.8% | +15.3% | +26.2% | +50.2% |
| 补集 RKL>0.2 | 9,619 | 1.6613 | 2.0941 | +39.3% | +23.8% | +47.4% | +57.0% |
| 补集 H_S≤1,H_T<1（RKL≤0.2） | 67,391 | 0.0117 | 0.0260 | -209.8% | -70.2% | -389.7% | -21.0% |
| 全池 | 86,803 | 0.3599 | 0.4241 | +55.0% | +34.8% | +58.0% | +68.9% |

### 2b. 补集按熵象限（阈值 1.0）

| 分组 | n | base RKL | base FKL | RKL-arm RKL | RKL-arm FKL | FKL-arm RKL | FKL-arm FKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 补集 H_S>1,H_T<1 | 2,307 | 2.1315 | 1.1987 | +54.9% | +19.6% | +56.1% | +46.2% |
| 补集 H_S>1,H_T≥1 | 4,672 | 1.4501 | 1.5453 | +26.3% | -4.6% | +37.4% | +39.0% |
| 补集 H_S≤1,H_T≥1 | 3,031 | 1.4321 | 3.3787 | +38.9% | +42.8% | +50.2% | +71.4% |

### 2c. 与其他 shape 区域的关系

| 分组 | n | base RKL | base FKL | RKL-arm RKL | RKL-arm FKL | FKL-arm RKL | FKL-arm FKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| broad_broad \ T | 7,454 | 1.5356 | 1.6660 | +33.7% | +5.5% | +43.0% | +45.6% |
| broad_sharp \ T | 795 | 2.9286 | 1.3023 | +62.0% | +35.2% | +62.1% | +54.1% |
| sharp_broad \ T | 1,370 | 1.6099 | 4.8830 | +43.8% | +55.9% | +54.5% | +78.7% |

## 3. 补集 RKL>0.2 位置按 RKL 分档

| RKL₁ 区间 | n | RKL-arm RKL | RKL-arm FKL | FKL-arm RKL | FKL-arm FKL |
|---|---:|---:|---:|---:|---:|
| 0.2-0.5 | 1,657 | -44.9% | -46.1% | -34.0% | +21.7% |
| 0.5-1 | 2,579 | +2.1% | -3.5% | +12.9% | +44.2% |
| 1-2 | 2,824 | +29.3% | +21.0% | +37.9% | +55.1% |
| 2+ | 2,559 | +56.4% | +44.2% | +63.6% | +67.4% |

## 4. held-out：未进入训练的 64 条固定轨迹

| model | RKL | RKL red | FKL | FKL red | n |
|---|---:|---:|---:|---:|---:|
| base | 0.35599 | +0.0% | 0.43590 | +0.0% | 122159 |
| rkl | 0.23706 | +33.4% | 0.35508 | +18.5% | 122159 |
| fkl | 0.23969 | +32.7% | 0.21783 | +50.0% | 122159 |

## 5. held-out：教师生成 aime24/aime25/amc23

| model | RKL | RKL red | FKL | FKL red | n |
|---|---:|---:|---:|---:|---:|
| base | 0.46804 | +0.0% | 0.32302 | +0.0% | 2204546 |
| rkl | 0.43044 | +8.0% | 0.40873 | -26.5% | 2204546 |
| fkl | 0.49451 | -5.7% | 0.30557 | +5.4% | 2204546 |

### 分 benchmark（降幅）

| bench | RKL-arm RKL | RKL-arm FKL | FKL-arm RKL | FKL-arm FKL |
|---|---:|---:|---:|---:|
| aime24 | +8.4% | -27.2% | -5.2% | +4.9% |
| aime25 | +7.4% | -23.6% | -7.0% | +4.7% |
| amc23 | +8.6% | -30.8% | -4.0% | +7.5% |
## 6. 要点

- 选中 T：RKL-arm RKL +88.0% / FKL +63.7%；FKL-arm RKL +95.0% / FKL +96.7%。
- 非选中补集：RKL-arm RKL +26.8% / FKL +15.3%；FKL-arm RKL +26.2% / FKL +50.2%。
- 补集 RKL>0.2：RKL-arm RKL +39.3% / FKL +23.8%；FKL-arm RKL +47.4% / FKL +57.0%。
- held-out repl64：RKL-arm RKL +33.4% / FKL +18.5%；FKL-arm RKL +32.7% / FKL +50.0%。
- held-out teacher-eval：RKL-arm RKL +8.0% / FKL -26.5%；FKL-arm RKL -5.7% / FKL +5.4%。

## 7. 校验

- base eval RKL 0.359947 vs metrics step1 0.359947 (-0.000%)
- base eval FKL 0.424102 vs metrics step1 0.424102 (+0.000%)

> 训练日志最后一行记录的是第 200 步更新前的指标，而 checkpoint 已更新 200 次。

## 8. 产物

- `/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/both_low_ent_vs_base_20261127/eval/pool_position_kl.npz`
- `eval/pool_position_kl.summary.json`
- `eval/holdout_repl64.json`
- `eval/teacher_eval_kl.json`
- `/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/both_low_ent_rkl_lr3e6_20261127/train/metrics.jsonl`
- `/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/both_low_ent_fkl_lr3e6_20261127/train/metrics.jsonl`
