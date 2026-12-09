# H_S < H_T 门控的跨配置分析（2026-11-18）

## 0. 一句话

同一个 `H_S < H_T` 动态 mask，在两组模型配置上表现出完全不同的后果。根因不是"gate 方向选错"这一条，而是：

1. **base 学生的熵尺度**不同（我们近 one-hot，另一组已经偏宽）；
2. **错半边承载的 RKL 质量**不同（我们 83% 在真修正，另一组 55% 在熵增）；
3. **mask 是否自否定 + 1/M 是否退化**不同（我们稳在 11%，另一组塌到 0.09%）；
4. 共享参数让选中位置的**单向质量分配梯度**扩散到补集，而补集没有相反梯度。

准确的三口径表述：

- **按 token 预算**：这条 gate 主要是熵增正则（两组 over-cover 都约占 85% token）；
- **按 selected RKL**：我们 17% 熵增 / 83% 真修正，另一组 55% / 45%；
- **按 total RKL**：另一组把最大的修正块（complement top1-diff，29.0% total RKL）完全排除；我们也排除了 42.3% total RKL 的同类块，但仍能到 50%，说明"排除补集"不是单独的决定因素，必须和"base 已偏宽 + mask 自否定 + 1/M"叠加才会炸。

---

## 1. 数据与口径

### 1.1 我们的固定池

- 64 条固定轨迹，86,803 个 response 位置；数据 `outputs/multiquery_fixed_20261109/teacher_logp.jsonl`，选中行 `state_diversity/selected_64.json`。
- base 学生：第一次 optimizer step 之前，`outputs/long_run_20261112/rkl/step_0001.npz`；每位置保存学生/教师 top-60 并集的 log-prob，并集覆盖概率质量：
  - 学生 0.99946，教师 0.99953。
- 所有 H、pS、pT、RKL 都在并集上重新归一化后计算；并集外质量 <0.06%，对结论无影响。

### 1.2 端点重放

- `entropy_dyn` lr=3e-6、270 步：`outputs/entropy_dyn_lr3e6_20261117/train/step_0270`。用 CPU 重放 `scripts/analysis/record_checkpoint_union_logp_cpu.py`，输出 `outputs/entropy_dyn_lr3e6_20261117/checkpoint_logp/checkpoint_logp.npz`；并集质量 0.9990。
- all-RKL 参考：`outputs/allrkl_ckpt_20261114/rkl/step_0250`（lr=1e-6、250 步），同样重放，输出 `outputs/allrkl_ckpt_20261114/rkl/step_0250_checkpoint_logp/checkpoint_logp.npz`；并集质量 0.9996。

重放命令：

```bash
python -I - <<'PY'
import numpy as np
np.savez_compressed('/tmp/positions_all.npz', all=np.ones(86803, dtype=bool))
PY

python -I scripts/analysis/record_checkpoint_union_logp_cpu.py \
  --checkpoint outputs/entropy_dyn_lr3e6_20261117/train/step_0270 \
  --positions-npz /tmp/positions_all.npz --flag all \
  --out-dir outputs/entropy_dyn_lr3e6_20261117/checkpoint_logp --threads 20
```

### 1.3 可复现分析脚本

- `scripts/analysis/analyze_entropy_gate_regime.py`
  - 计算 base 与重放 checkpoint 的 gate 几何、RKL 分解、端点分组统计；
  - 本次输出：`outputs/entropy_gate_regime_20261118/analysis.json`。

```bash
python -I scripts/analysis/analyze_entropy_gate_regime.py \
  --ckpt-logp dyn270=outputs/entropy_dyn_lr3e6_20261117/checkpoint_logp/checkpoint_logp.npz \
              all250=outputs/allrkl_ckpt_20261114/rkl/step_0250_checkpoint_logp/checkpoint_logp.npz \
  --out-json outputs/entropy_gate_regime_20261118/analysis.json
```

### 1.4 另一组配置的数据

由用户 2026-11-17/18 提供，不在本仓库内；包括固定轨迹 `dh_neg`、on-policy `sample-token dh_neg`、以及 `reverse_kl` / `sample_reverse_kl` 的确认。本文按用户给出的表格引用，不重新计算。

---

## 2. 我们的 base gate 几何

`H_S < H_T`（direction lt，`entropy_dyn`）在 base 上的选中集：

| 组 | 位置数 | 占比 | H_S | H_T | pS(y) | pT(y) | pS(t1T) | pT(t1T) | pS(y)>pT(y) | pS(t1T)>pT(t1T) | top1 相同 | top5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 选中 H_S<H_T | 36,775 | 42.37% | 0.1884 | 0.3704 | 0.9141 | 0.8076 | 0.8393 | 0.8697 | 96.51% | 84.32% | 85.32% | 0.9935 |
| 补集 | 50,028 | 57.63% | 0.2465 | 0.1390 | 0.8846 | 0.8721 | 0.8781 | 0.9560 | 12.20% | 1.09% | 90.31% | 0.9895 |
| 全部 | 86,803 | 100% | 0.2219 | 0.2370 | — | — | — | — | — | — | — | — |

- 全局 `mean(H_S−H_T) = −0.0152`：base 学生整体比教师略尖。
- 选中集 RKL 份额 40.95%，补集 59.05%。
- 选中集 top5 0.9935，教师 top5 0.9843；补集学生 0.9895，教师 0.9950。两组都高度 peaked。

**关键**：按位置数看，我们的 gate 和另一组一样偏，甚至更偏（pS(y)>pT(y) 96.5% vs 79.7%；over-cover 84.3% vs 84.7%）。所以"位置数口径"不能解释两组的后果差异。

---

## 3. 我们选中集的 RKL 质量结构

### 3.1 按 top1 相同/不同拆

| 子集 | 位置数 | 占选中位置 | 占选中 RKL | mean RKL | H_S | H_T | pS(y) | pT(y) | pS(t1T) | pT(t1T) | top5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| top1 相同 | 31,378 | 85.32% | **18.22%** | 0.0743 | 0.0984 | 0.2153 | 0.9549 | 0.9136 | 0.9708 | 0.9259 | 0.9974 |
| top1 不同 | 5,397 | 14.68% | **81.78%** | 1.9383 | 0.7114 | 1.2720 | 0.6769 | 0.1908 | 0.0749 | 0.5425 | 0.9708 |

- top1 相同的 85% 位置：学生近 one-hot，教师只是尾巴更长；RKL 中位数 6.8e-4，59% 位置 RKL<0.01，基本冻结。它们只承载 18.2% 的 selected RKL。
- top1 不同的 15% 位置：学生把 0.075 给教师 top1（教师给 0.543），把自己 top1 拿到 0.773（教师只给 0.175）。这是"学生自信地选错、教师有具体替代"的位置，承载 81.8% 的 selected RKL，是真正的方向修正。

### 3.2 按 over-cover / under-cover 与 total RKL 拆

| 组 | 子组 | token 占比 | total RKL 占比 | mean RKL |
|---|---|---:|---:|---:|
| selected | top1 same | 36.1% | 7.5% | 0.0743 |
| selected | top1 diff | 6.2% | 33.5% | 1.9383 |
| complement | top1 same | 52.0% | 16.8% | 0.1159 |
| complement | top1 diff | 5.6% | **42.3%** | 2.7225 |
| selected | over-cover | 35.7% | 7.1% | 0.0715 |
| selected | under-cover | 6.6% | 33.9% | 1.8335 |
| complement | over-cover | 0.6% | 0.7% | 0.4305 |
| complement | under-cover | 57.0% | 58.3% | 0.3679 |

- 我们的 selected RKL 中，over-cover 只占 **17.3%**（7.1/40.95），under-cover 占 **82.7%**（33.9/40.95）。
- 补集 top1-diff 占 total RKL 42.3%，比整个 selected mask（41.0%）还大，且完全被 gate 排除。即便如此，`entropy_dyn` lr3e-6/270 仍到 50.00%——说明"排除最大修正块"不是单独的决定因素。

---

## 4. 端点：dyn270 与 all-RKL 250

### 4.1 dyn lr3e-6 step270

| 指标 | 值 |
|---|---:|
| 全局 H_S | 0.3299 |
| 全局 H_T | 0.2370 |
| 全局 mean dh | +0.0928 |
| 全局 RKL mean | 0.2219 |
| 当前 mask 占比 | 11.27%（9,785） |
| 当前 mask 占 total RKL | 6.95% |
| 当前 mask H_S / H_T | 0.6303 / 0.7693 |
| 当前 mask pS(y) / pT(y) | 0.6855 / 0.6364 |
| 当前 mask pS(t1T) / pT(t1T) | 0.7593 / 0.7344 |
| 当前 mask top5 / 教师 top5 | 0.9702 / 0.9602 |

当前 mask 内部：

| 子集 | 位置数 | 占 mask | H_S | H_T | pS(t1T) | pT(t1T) | top5 | RKL mean | 占 mask RKL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| top1 相同 | 8,708 | 89.0% | 0.535 | 0.671 | 0.829 | 0.773 | 0.977 | 0.090 | 58.4% |
| top1 不同 | 1,077 | 11.0% | 1.401 | 1.566 | 0.197 | 0.424 | 0.913 | 0.517 | 41.6% |

按 base 组端点：

| base 组 | H_S base→270 | H_T | pS(t1T) base→270 | RKL base→270 | top5 base→270 |
|---|---:|---:|---:|---:|---:|
| base H_S<H_T | 0.1884→0.4221 | 0.3704 | 0.8393→0.8223 | 0.3478→0.1739 | 0.9935→0.9825 |
| base H_S>H_T | 0.2465→0.2620 | 0.1390 | 0.8781→0.8919 | 0.3686→0.2572 | 0.9895→0.9897 |

- 我们也过冲：整体 H_S 0.3299 > 教师 0.2370；base 选中组 0.4221 > 0.3704。
- 但 top5 仍 0.98–0.99，质量主要在教师 top5 内部重分配，没有大量跑到远尾。
- mask 轨迹（lr3e-6）：42.4% → 34.3%(10) → 27.2%(20) → 18.1%(40) → 12.3%(60) → 10.3%(100) → 10.3–11.0%(step 120–271)。
- 训练日志：`rkl_sel 0.3469→0.1274`，`rkl_all 0.3599→0.2224`，`fkl_all 0.4241→0.1343`。

### 4.2 all-RKL 250（lr1e-6，参考）

| 指标 | 值 |
|---|---:|
| 全局 H_S / H_T | 0.2035 / 0.2370 |
| 全局 mean dh | −0.0335 |
| 全局 RKL mean | 0.2391 |
| 当前 H_S<H_T 占比 | 52.34% |
| 当前 H_S<H_T 占 total RKL | 48.23% |

- base H_S<H_T 组：H_S 0.1884→0.2027，RKL 0.3478→0.2744，top5 0.9935→0.9931。
- base H_S>H_T 组：H_S 0.2465→0.2041，RKL 0.3686→0.2131，top5 0.9895→0.9924。
- 即 all-RKL 250 把两组都压到约 0.20，并没有复现教师的分组熵（0.37 / 0.14）；它整体仍然远离教师。

### 4.3 评测结果

| 臂 | macro acc | pass@4 | aime24 | aime25 | amc23 |
|---|---:|---:|---:|---:|---:|
| base | 20.49% | 33.06% | — | — | — |
| all-RKL 200 (lr1e-6) | 34.58% | 55.56% | 25.00 | 20.00 | 58.75 |
| all-RKL 250 (lr1e-6) | 35.49% | 54.72% | 27.50 | 15.83 | 63.13 |
| entropy_dyn 200 (lr1e-6) | 31.25% | 46.1% | 21.67 | 15.83 | 56.25 |
| **entropy_dyn 270 (lr3e-6)** | **50.00%** | **68.61%** | 38.33 | 34.17 | 77.50 |
| **highkl_dyn 200 (lr3e-6, 参考)** | **54.10%** | **73.61%** | 49.17 | 35.00 | 78.13 |
| dyn_highkl_top1 200 (lr3e-6) | 48.13% | 66.11% | 42.50 | 25.00 | 76.88 |

- `dyn_highkl_top1`（高 KL + top1 对齐）48.13/66.11，比 highkl 低 5.97pp acc / 7.50pp pass，主要输在 aime25（25.00 vs 35.00）。step1 选中 10.4% vs highkl 21.9%；被 `argmax(p_S)==argmax(p_T)` 过滤掉的约 1 万高 KL 位置全是 top1-diff。训练轨迹 RKL −58.1% / FKL −42.4%，也低于 highkl 的 −79.7% / −69.3%。这与"top1-diff 位置承载主要可修正 RKL"一致：高 KL 不够，去掉 top1-diff 会损失方向修正。
- `entropy_dyn` lr3e-6 的 50% 伴随 19.2k/19.0k 平均长度、34.2%/26.7% 截断；highkl 臂同样 lr3e-6、200 步，长度 16.5k/16.8k、截断 27.5%/21.7%，macro 更高（54.10%），全局 RKL 0.0732（−79.7%）。
- 所以 50% 不是"entropy gate 学会教师"的证据；更可能是 peaked base 上的探索/长度效应。同方向在 lr1e-6/200 时只有 31.25%，低于 all-RKL 34.58%。

---

## 5. 另一组配置的数据（用户提供）

### 5.1 base gate 几何

| 组 | 占比 | H_S | H_T | pS(y) | pT(y) | pS(t1T) | pT(t1T) | pS(y)>pT(y) | pS(t1T)>pT(t1T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 选中 H_T>H_S | 29.6% | 0.738 | 0.899 | 0.679 | 0.641 | 0.756 | 0.719 | 79.7% | 84.7% |
| 补集 | 70.4% | 0.773 | 0.607 | 0.714 | 0.743 | 0.757 | 0.818 | 16.8% | 6.8% |

- base 全局：H_S 0.762，H_T 0.694，`mean dh = +0.069`；70.4% 位置 H_S>H_T。**学生整体已经比教师宽。**

### 5.2 mask 自否定

固定轨迹 `dh_neg`（full-batch）：

| step | mask 比例 | mean_dh（全部） | mean_abs_dh | mean_dh（mask 内） | H_S（mask 内） | H_T（mask 内） |
|---:|---:|---:|---:|---:|---:|---:|
| base | 29.56% | +0.0690 | 0.164 | −0.1614 | 0.738 | 0.899 |
| 10 | 22.62% | +0.1033 | 0.165 | −0.1344 | 0.772 | 0.907 |
| 20 | 8.64% | +0.1672 | 0.181 | −0.0580 | 0.795 | 0.853 |
| 30 | 1.43% | +0.2389 | 0.240 | −0.0249 | 0.662 | 0.687 |
| 70 | 0.128% | +0.2667 | 0.267 | −0.0059 | 0.268 | 0.274 |
| 90 | 0.092% | +0.2825 | 0.283 | −0.0069 | 0.253 | 0.260 |

- mask 内 gap 快速趋近 0；mask 内教师熵从 0.899 迁到 0.260，后期只剩"双方都接近确定、教师稍宽"的近-tie。
- 全局 mean dh 单调变正，step30 后 `mean_dh ≈ mean_abs_dh`，几乎所有 token 都 H_S>H_T。

on-policy sample-token 对照：

| step | mask | mean_dh（全部） | mean_dh（mask 内） | H_S / H_T（mask 内） |
|---:|---:|---:|---:|---:|
| 1 | 45.1% | +0.019 | −0.174 | 0.821 / 0.995 |
| 10 | 30.4% | +0.092 | −0.150 | 0.805 / 0.955 |
| 20 | 11.6% | +0.180 | −0.087 | 0.767 / 0.854 |
| 30 | 1.58% | +1.243 | −0.325 | 1.514 / 1.839 |
| 37 | 0.43% | +2.838 | −0.142 | 1.102 / 1.243 |

- 固定轨迹是 mask 内 gap 趋近 0；on-policy 是全局 mean dh 爆炸、mask 只剩极端残差——发散形态。

### 5.3 RKL 分解

| group | token % | RKL % | mean RKL | median RKL |
|---|---:|---:|---:|---:|
| top1 same | 88.6% | 59.2% | 0.0755 | 0.0161 |
| top1 diff | 11.4% | 40.8% | 0.4049 | 0.2886 |
| selected | 29.6% | 27.6% | 0.1057 | 0.0382 |
| selected & top1 same | 26.0% | 15.8% | 0.0689 | 0.0267 |
| selected & top1 diff | 3.6% | 11.8% | 0.3712 | 0.2719 |
| complement | 70.4% | 72.4% | 0.1161 | 0.0215 |
| complement & top1 same | 62.6% | 43.3% | 0.0782 | 0.0110 |
| complement & top1 diff | 7.8% | **29.0%** | 0.4205 | 0.2965 |
| selected over-cover | 25.1% | 15.2% | 0.0688 | 0.0254 |
| selected under-cover | 4.5% | 12.4% | 0.3110 | 0.2086 |
| selected over-cover & top1 same | 24.9% | 14.8% | 0.0674 | 0.0248 |
| selected under-cover & top1 diff | 3.4% | 11.4% | 0.3775 | 0.2778 |

三口径：

1. **token / 梯度权重**：84.7% 的 selected token 是 over-cover → 熵增正则占绝对大头。
2. **selected RKL**：over-cover 55.1%，under-cover 44.9% → 55% 熵增 + 45% 真修正。
3. **total RKL**：over-cover 只占 15.2%；complement top1-diff 占 29.0%，比整个 selected mask（27.6%）还大，且被 gate 排除。

### 5.4 端点（用户表）

| 模型/组 | H_S | pS(y) | pS(t1T) | top5 | KL |
|---|---:|---:|---:|---:|---:|
| dh_neg step90 selected | 1.205 | 0.589 | 0.644 | 0.905 | 0.067 |
| dh_neg step90 complement | 0.883 | 0.701 | 0.751 | 0.928 | 0.078 |
| all-token step70 selected | 0.882 | 0.644 | 0.723 | 0.946 | 0.004 |
| all-token step70 complement | 0.603 | 0.744 | 0.819 | 0.962 | 0.003 |
| teacher selected | 0.899 | 0.641 | 0.719 | 0.944 | 0 |
| teacher complement | 0.607 | 0.743 | 0.818 | 0.961 | 0 |

- dh_neg 在 selected 组过冲到 H_S 1.205 > 教师 0.899，top5 0.905 < 教师 0.944：外尾总质量超过教师。
- 补集也被带平：H_S 0.773→0.883（教师 0.607），pS(t1T) 0.757→0.751。
- all-token baseline 在两组都基本等于教师（KL 0.003–0.004）。

### 5.5 损失方向确认

- `scripts/opd/train_fixed_traj_dhneg.sh`、`train_fullvocab_dhneg.sh`：`OPD_LOSS_TYPE=reverse_kl`；
- `train_sample_token_dhneg.sh`：`sample_reverse_kl`；
- `src/opd/losses.py::_reverse_kl_chunk`：`per_token = (s_lp.exp() * (s_lp - t_lp)).sum(-1)`，即 KL(p_S||p_T)。

所以不是 FKL；远尾过冲不是 KL 方向搞反，而是 mask 自否定 + 1/M 退化 + 全局耦合。

---

## 6. 两组的三个口径对照

| 口径 | 另一组 dh_neg | 我们 entropy_dyn（base） |
|---|---:|---:|
| selected 里 over-cover 的 token 占比 | 84.7% | 84.3% |
| over-cover 占 **selected RKL** | **55.1%** | **17.3%** |
| over-cover 占 **total RKL** | 15.2% | 7.1% |
| selected top1-diff 占 selected RKL | ≈42% | **81.8%** |
| complement top1-diff 占 total RKL | 29.0% | **42.3%** |
| base 全局 mean(H_S−H_T) | **+0.069（已偏宽）** | **−0.015（略偏尖）** |
| mask 终态 | 29.2% → **0.09%** | 42.4% → **11% 平台** |
| mask 内 H_T 终态 | ≈0.26 | 0.769（当前 mask） |
| 全局 mean dh 终态 | +0.283 | +0.093 |

- 两组的 token 口径几乎相同（84.7% vs 84.3%），但 selected RKL 口径完全相反（55/45 vs 17/83）。
- 两组的补集 top1-diff 都是最大的修正块；我们排除得更多（42.3% vs 29.0%），但仍能到 50%，说明"排除"必须和"base 偏宽 + mask 自否定 + 1/M"叠加才致命。

---

## 7. 分布层面的机制

### 7.1 精确分解

把共享 top1 token 记为 `a`，学生 `p`，教师 `q`：

\[
\mathrm{KL}(p\|q)
=\underbrace{\mathrm{KL}\big(\mathrm{Bern}(p_a)\,\|\,\mathrm{Bern}(q_a)\big)}_{A:\ top1\text{ 与“其余”的质量分配}}
+\underbrace{(1-p_a)\,\mathrm{KL}(r_p\|r_q)}_{B:\ 尾部内部的形状}
\]

- **A 项**：top1 拿多少质量、其余拿多少质量；改变的是集中/分散程度，即熵的方向。
- **B 项**：在“其余”内部，质量分给哪些 token；改变的是尾部形状，即方向。

两项可以独立变化：两个分布可以熵相同（A 项相同），但尾部 token 完全不同（B 项不同）。

### 7.2 gate 对 A 项做了整流

- RKL 的局部最优是 `p=q`。A 项在 `p_a>q_a` 时把 `p_a` 往下推（top1→尾部，熵增）；在 `p_a<q_a` 时把 `p_a` 往上推（尾部→top1，熵减）。
- `H_S<H_T` 典型情况下选中 `p_a>q_a` 的一侧，即 A 项"熵增"的那一半。
- 当 `p_a` 追到 `q_a`、`H_S` 接近 `H_T` 时，dynamic mask 把位置丢掉；A 项的反向（熵减）**永远不会被应用**。
- 补集 `H_S>H_T`（`q_a>p_a`）完全不选，也没有反向 A 项。
- 因此整个 loss 的 A 项是单向的：**只允许 top1→尾部，不允许尾部→top1。** 这是一个被整流过的质量分配梯度，不是完整的 KL。

### 7.3 B 项仍是双向的

- gate 不约束尾部条件分布；B 项是完整的 `KL(r_p||r_q)`，可以在尾部 token 之间双向搬质量，可以让尾部条件分布变尖或变平。
- 所以准确说法是：**mask 在 A 项（整体熵/质量分配）上只熵增不熵减；在 B 项（尾部形状）上仍是双向 shape 修正。**
- RKL 的 mode-seeking 体现在 B 项：`q_v≈0` 而 `p_v>0` 会被重罚，`q_v>0` 而 `p_v=0` 不罚。所以 B 项倾向于少覆盖教师的远尾；它不会主动把学生外尾质量推到超过教师。
- 端点 `p_a<q_a`、top5 外质量 > 教师，不是 RKL 的局部最优；是单向 A 项 + 共享参数/全局漂移把质量分配推过了 `q`。

### 7.4 两边非 one-hot 是必要条件

- **教师非 one-hot**：若 `H_T=0`，`H_S<H_T` 不可能成立，gate 不选。
- **学生非 one-hot**：RKL 对 token `v` 的梯度是

\[
g_v=p_S(v)\big[\log(p_S(v)/p_T(v))-\mathrm{KL}\big]
\]

这里 `tail` 指**共享 top1 token `a` 之外的其余 token**，`p_S(tail)=1−p_S(a)`，即 `analyze_topmatch_broad_tail.py` 里的 `tail1`；**不是** top5 之外的远尾（`tail5=1−top5 mass`）。严格 one-hot 时 `p_S(tail)=0`，尾部 token 的梯度 `g_v=p_S(v)[...]` 全为 0（退化驻点）；近 one-hot 时尾部梯度 `∝ p_S(v)`，很小。A 项（top1 与其余的质量分配）的可动幅度还由 `p_a` 与 `q_a` 的差、以及教师尾部宽度（`H_T`）决定，不只是 tail。

- 所以两边都必须有尾部质量，gate 才有东西可动；但"有"不等于"危险"：
  - 我们 base 的 **top1-same 位置**（占选中 85.3%）`p_S(a)=0.971`，`p_S(tail)≈3%`；选中集整体 `1−pS(t1T)=16.1%`、`tail5=0.65%`；top1-diff 子集（选中 14.7%、selected RKL 81.8%）`p_S(top1)=0.075`，tail 92.5%——这些不是近 one-hot，而是"学生自信选错"的位置，B 项在这里本来就能动。
  - 另一组 base 选中集 `p_S(t1T)≈0.756`，`1−p_S(t1T)≈24%`（top1-same 占约 88%，近似代表共享 top1 的尾部质量）；且 gate 位置的教师熵在 0.9–1.8，A 项的可动幅度也大。两组在 top1-same 口径上 tail 差一个量级，B 项（尾部重排）和 A 项（质量分配）都更能动。

### 7.5 为什么另一组会炸

三件事叠加：

1. base 已经全局偏宽（`mean dh +0.069`），A 项的单向熵增没有制动；
2. selected 的 over-cover 位置占 84.7% token、55.1% selected RKL——A 项占更新的大头；
3. mask 自否定：29.6%→1.4%(30)→0.09%(90)。剩下的近-tie 位置 `dh≈0.006`、`H_T≈0.26`，没有方向信息；loss 的 1/M 平均退化成"只拟合这几十个位置"。

按用户数据，global dh 的涨幅主要在前 30 步（+0.069→+0.239），后半段只再加 +0.044。**根因是 gate 本身的单向熵增（A 项棘轮），这在正常 OPD（非固定轨迹）里同样存在**（见 7.7）；"早期大 mask 的单向压平"只是它在这一训练形态里的表现。1/M（按选中 token 数归一）是放大器：它让后期漂移停不下来、目标退化。更准确地说，1/M 不是把总梯度简单放大 300 倍，而是把"平均"变成"只拟合这几十个位置"。

### 7.6 为什么我们没炸

1. base 全局略尖（`−0.015`），单向熵增起点不在错误方向；
2. selected RKL 的 83% 在 top1-diff，更新主要在做"把质量从学生错误 top1 挪到教师的具体替代 token"，不是在改尾巴；
3. 近 one-hot 的尾部概率只有 1e-4 量级，RKL 想改也改不动，mask 从 42% 只缩到 11% 就停住，没有进入"大 mask 快速压平 + 1/M 退化"的区间。

### 7.7 补记：正常 OPD（非固定轨迹）的同一现象

用户 2026-11-18 指出：此前正常 OPD（非固定轨迹、sample-token）只开 `H_S < H_T` 也复现了崩溃。这排除了"固定池 mask 自否定 + 1/M 是主因"的解读，修正后的排序如下。

- **两种训练形态共有的不变量是 gate 本身**：`H_S<H_T` 选中的位置，RKL 的收敛点 `p_T` 熵更高，因此该位置的期望更新是加熵；补集 `H_S>H_T`（往教师走要减熵）永远不训。位置一旦追到 `H_S≈H_T` 就被 mask 掉，反向的减熵更新永远不施加——这是一个单向棘轮，与轨迹是否固定、mask 是否固定无关。
- **已有数据就是正常 OPD 版本**：on-policy sample-token 表里 mask 45.1%→0.43%、全局 `mean dh +0.019→+2.838`，没有固定池也照样炸，而且更极端；固定池的 0.09% 只是同一棘轮在固定分母下的可见形态。
- **1/M 也不是固定池独有**：`compute_sample_reverse_kl_loss(position_mask=...)` 与 `_opd_training_step` 都按"全局选中 token 数"归一（代码注释明确写明与 fixed-pool 臂一致）。所以它是放大器，不是区分两种形态的变量。
- **真正的区分变量是 base 的可动质量与起点熵**：我们近 one-hot，top1-same 位置 `p_S(tail)≈3%`（定义见 7.4：`tail = 1−p_S(共享 top1)`，不是 top5 外的远尾）、59% 选中位置 RKL<0.01（中位 6.8e-4），同一单向 gate 在 270 步里只把全局 `mean dh` 从 −0.015 推到 +0.093（`H_S` 0.222→0.330，教师 0.237），选中组 0.188→0.422（教师 0.370）——**同样在过冲，只是被近 one-hot 卡住**，不是机制不同；另一组 top1-same 口径 `p_S(tail)≈24%`，同样步长能搬的质量大一个量级，于是 +0.069→+0.283（固定轨迹）/+2.84（sample-token）。

修正后的因果排序：

1. 根因（两种形态共有）：`H_S<H_T` 是单向熵增 gate（A 项棘轮）；
2. regime 条件：base 尾部质量/起点熵（近 one-hot → 慢性漂移；已偏宽 → 失控）；
3. 放大器：按选中 token 数归一（1/M）、共享参数导致的全局漂移、补集无反向梯度；mask 塌缩是症状；
4. 非必要：固定轨迹、静态/动态 mask、1/M 的"固定池版本"。

因此后续若修，应补上缺失的减熵半边（两侧都训，或选 `H_T<H_S`/under-cover/top1-diff），而不是只给动态 mask 加 floor——floor 只改变棘轮的刹车位置，不提供反向。

---

## 8. 关于 50% 的归因

- `entropy_dyn` lr3e-6/270：整体 RKL 0.2219，all-RKL 250 是 0.2391，并没有更贴教师；补集（57.6% 位置、93% 剩余 RKL）没训练，base H_S>H_T 组仍 0.262 vs 教师 0.139。
- 当前 mask 只占剩余 RKL 6.95%；一条只碰 7% KL 的臂让 macro 从 34.6% 到 50%，更像是 peaked base 上的熵增/探索正则 + 长 CoT（19k、trunc 34%/27%），而不是逐 token 对齐教师。
- 它也不稳定：同方向 lr1e-6/200 只有 31.25%，低于 all-RKL 200 的 34.58%。
- 参考：highkl_dyn（动态 RKL>0.2，lr3e-6，200 步）到 54.10/73.61，长度更短、截断更低、全局 RKL −79.7%。这说明"稀疏动态 mask"本身可以很强，但 `H_S<H_T` 不是最优选择，高 KL / 可修复核心更直接。

---

## 8.5 非训练轨迹上的 FKL/RKL（新增评测指标）

从 2026-11-18 起，评测增加"非训练轨迹上的 exact full-vocab FKL/RKL 降幅"，与 TA-OPD 训练日志里的 `mean_rkl_all` / `mean_fkl_all` 同口径。

**非训练集**：

- `outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json`；
- 64 条轨迹，16 个 query 各 4 条，共 122,159 个 response 位置；
- 与训练用的 `selected_64.json` 交集为 0；
- 教师 top-60 已预计算：`repl_20261111/teacher_allpos_repl64.npz`。

**指标**：

- `RKL = Σ_v p_S(v)[log p_S(v) − log p_T(v)]`；
- `FKL = Σ_v p_T(v)[log p_T(v) − log p_S(v)]`；
- 每个位置算一次，再对所有位置取平均；降幅相对 base 学生。

**脚本**：

- `scripts/analysis/eval_holdout_kl.py`（CPU，teacher+student，全词表）；
- 队列 watcher：`scripts/analysis/run_holdout_kl_watch_20261118.sh`，在 TA-OPD/TIP/EOPD 的 checkpoint 还存在时（benchmark eval 期间）运行，结果写到 `outputs/<arm>/eval/holdout_kl.json`。

**参考 baseline**：`rkl_allpos_repl64_exact/metrics.jsonl` 的 step1（base 学生）在 repl64 上为 RKL 0.35599、FKL 0.43590；本次脚本会对 base 重算并核对。

已有 checkpoint 的结果（`outputs/entropy_gate_regime_20261118/holdout_kl.json`，2026-11-18 12:45）：

| 模型 | RKL | RKL 降幅 | FKL | FKL 降幅 |
|---|---:|---:|---:|---:|
| base Qwen3-1.7B | 0.35590 | — | 0.43508 | — |
| entropy_dyn lr3e-6 step270 | 0.26488 | **−25.57%** | 0.18827 | **−56.73%** |
| all-RKL 250 (lr1e-6) | 0.26543 | **−25.42%** | 0.34154 | **−21.50%** |

- base 与 `rkl_allpos_repl64_exact` step1 的参考值（RKL 0.35599 / FKL 0.43590）相差 <0.2%，脚本口径核对通过。
- `entropy_dyn 270` 与 `all-RKL 250` 的 held-out RKL 降幅几乎相同（−25.6% vs −25.4%），但 entropy 臂的 FKL 降幅大得多（−56.7% vs −21.5%）。即它在非训练轨迹上明显改善了教师 support 的覆盖/减少了学生过度铺开，而不仅是训练轨迹记忆；这与训练日志里 `fkl_all −68.3%` 的方向一致，且确有泛化。
- 但这仍不能单独解释 50.00% vs 35.49% 的 benchmark 差距：FKL 降幅是分布泛化指标，不是能力指标；highkl（54.10）和 dyn_highkl_top1 的权重已在 benchmark eval 后删除，无法补算 held-out 指标。
- `dyn_highkl_top1` 的 step_0200 在 12:09 benchmark eval 后已删，held-out 缺失；训练轨迹上 step200 为 RKL 0.15063（−58.1%）、FKL 0.24408（−42.4%），只能作为训练集参考，不能当 held-out。作为同口径参考，highkl 训练轨迹为 RKL 0.07324（−79.7%）/ FKL 0.13010（−69.3%）。
- TA-OPD/TIP/EOPD 由 watcher 在各自 eval 窗口内计算，结果写到 `outputs/<arm>/eval/holdout_kl.json`。

---

## 9. 分析历程（假设与修正）

1. **复算我们 base 的 gate**：发现按位置数与另一组同样偏（pS(y)>pT(y) 96.5% vs 79.7%；over-cover 84.3% vs 84.7%）。"gate 选错半边"在两组都存在，不能解释后果差异。
2. **拆 selected RKL**：我们 85% top1-same 位置只占 18.2% selected RKL；15% top1-diff 占 81.8%。真正发力的是"教师有具体替代 token"的位置。
3. **对照用户数据**：另一组 over-cover 占 55.1% selected RKL / 15.2% total RKL；complement top1-diff 占 29.0% total RKL；selected top1-diff 只占 ~42% selected RKL。三口径分开后，结论从"纯熵增"修正为"55/45 混合"。
4. **最初怀疑静态 mask / FKL**：用户确认是 reverse KL、且 mask 每步重算（29.6%→0.09%）。这两个假设排除，转向"mask 自否定 + 1/M + 全局耦合"。
5. **看 mask 动力学**：mask 内 dh→0、H_T→0.26；global dh +0.069→+0.283，且涨幅主要在前 30 步。确认主因是早期大 mask 的单向压平；1/M 是后期目标退化。
6. **A/B KL 分解**：把"top1 相同、教师长尾"拆成 A（质量分配/熵）和 B（尾部形状/方向）。gate 对 A 整流（只熵增），B 仍双向；RKL 的 mode-seeking 使 B 不会主动把外尾质量推到超过教师，端点的外尾溢出是 A 被推过 `q` 的过冲。
7. **最终结论**：两组差异不是 gate 方向，而是 base 熵尺度、selected RKL 质量结构、mask 自否定/1/M、补集是否有反向制动这四件事的组合。

---

## 10. 结论与可操作建议

### 10.1 结论

- 两组按 token 数的 over-cover 都约 85%，**不能用位置数判断 gate 好坏**；要看 selected RKL 和 total RKL。
- 我们的 gate 是 17/83（熵增/修正），另一组是 55/45；且另一组把 29.0% total RKL 的 complement top1-diff 完全排除。
- 另一组的失败 = **A 项单向（gate 根因）** + base 已偏宽（regime 条件）；mask 自否定、1/M、补集无制动是放大器与症状。正常 OPD 只开 `H_S<H_T` 也会复现（7.7），所以固定池 mask 不是必要条件。
- 我们的 50% 不是 teacher matching；更像 peaked base 上的探索/长度效应。同一方向在 lr1e-6/200 反而低于 all-token。
- reverse KL 已确认；远尾溢出不是 FKL，而是单向 A 项被全局漂移推过 `q`。

### 10.2 如果还要用 mask

- **高熵 base 不要用 `H_S<H_T`**。它是在给已经偏宽的模型继续加熵。
- 选**教师更确定/更尖、学生 under-cover**的位置：`H_T<H_S`、高 `q_T`、`pS(t1T)<pT(t1T)`、top1-diff。
- 用**固定预算/分位数 floor**（每步固定保留 top-K 或 K_min），避免 dynamic gate 自否定和 1/M 退化；归一化用固定分母或对 1/M 设上限。
- 监控两个量：`1 − top5 mass` 相对教师（有没有外尾溢出）、全局 `mean(H_S−H_T)`（有没有把整体推过教师）。
- 在我们的 ARG 口径里，可修复核心是：
  - `q_T≥0.9, pS(t1)∈[2%,50%], RKL≥0.1`：1,579 位置（1.8%），承载 19.6% RKL；
  - `q_T≥0.5, pS(t1)∈[1%,50%], RKL≥0.1`：6,174 位置（7.1%），承载 43.1% RKL。

### 10.3 需要避免的解读

- "selected 里 85% over-cover，所以 gate 纯熵增"：错。按 selected RKL，我们 83% 是真修正，另一组也有 45%。
- "端点是 RKL 把质量推到教师 top5 外"：错。RKL 的局部最优是教师；外尾溢出是 A 项被全局漂移推过 `q`，B 项（mode-seeking）反而倾向于少覆盖远尾。
- "我们 50% 说明 gate 选对了"：错。整体 RKL 没有更低，补集仍过平，且 lr/steps 与 all-RKL 不同；highkl 臂更高。

---

## 11. 限制

- base 与端点的 H/p/RKL 都在学生/教师 top-60 并集上计算（质量 0.9995 / 0.9990），不是全词表；并集外质量对结论影响可忽略。
- `entropy_dyn` step270 是 lr3e-6、270 步；all-RKL 250 是 lr1e-6、250 步。跨臂比较受 lr/步数混淆，报告中的 50% 归因已注明。
- 另一组数据来自用户，不在本仓库；本文未重新计算其 per-position 数组。
- 50.00/68.61 是单次 n=4 评测；截断率仍高，建议复评。
- highkl_dyn 的权重在评测后已删除，无法重放其端点 per-position 分布；本文只引用其训练日志与评测。

---

## 12. 产物

- 本报告：`outputs/entropy_gate_regime_20261118/REPORT_zh.md`
- 机器可读结果：`outputs/entropy_gate_regime_20261118/analysis.json`
- 分析脚本：`scripts/analysis/analyze_entropy_gate_regime.py`
- CPU 重放工具：`scripts/analysis/record_checkpoint_union_logp_cpu.py`
- base 固定池：`outputs/long_run_20261112/rkl/step_0001.npz`
- dyn270 重放：`outputs/entropy_dyn_lr3e6_20261117/checkpoint_logp/checkpoint_logp.npz`
- all250 重放：`outputs/allrkl_ckpt_20261114/rkl/step_0250_checkpoint_logp/checkpoint_logp.npz`
- 相关记忆：`project-entropy-gate-regime.md`
