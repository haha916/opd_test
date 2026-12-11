# Teacher-prefix 反事实实验（P0/P1）汇报

数据目录：`scripts/colab/teacher_prefix_20261124/`
官方产物：`analysis/TEACHER_PREFIX_CF.md`、`analysis/teacher_prefix_cf.json`
补充数字：本报告第 4 节由本地对同一 JSON/JSONL 重算，未改动原始产物。

## 0. 一句话结论

在 teacher 生成的 prefix 上，把 teacher top-1 token `v*` 硬插到 prefix 末尾（等价于把该位置概率直接拉到 100%，远强于任何训练能达到的局部修复），fixedfkl 续写的最终正确率平均只 **+1.7pp（cluster CI [−0.5, +4.1]）**，fixedrkl **−1.1pp（[−4.2, +1.8]）**；FKL−RKL 配对差 **+2.8pp（[−1.1, +7.1]）**。

- 主组 G1（FKL 独有修复）：FKL 臂 +3.1pp [−2.4, +8.9]，RKL 臂 +1.9pp [−4.4, +8.1]，都跨 0。
- 唯一 CI 不跨 0 的格子是 **G3（两边都没修到 1%）+5.0pp [+0.7, +10.0]**，但它由 4 个位置驱动（含一个 +50pp），在 RKL 臂翻成 −4.4pp，配对差 +9.4 [−1.4, +22.3] 也跨 0，不可作为正结论。
- 全实验功效不足：每组 20 个位置 × 8 样本，组均值 SE ≈ 5.6pp，单个位置的分辨率是 12.5pp；所有符号检验 p ≥ 0.37。
- 局部 FKL 修复幅度与结果收益**无关**：Spearman(U_force, ΔF−ΔR) ≈ 0，配对 dU 对 ΔF−ΔR 的 Spearman = −0.01（n=80）。

**解释边界**：这说明"在这些 teacher-prefix 状态上把 teacher top-1 对齐"的单状态直接收益上限约 4pp；不能排除参数级训练在这些位置上学到可泛化的行为（那需要另一类实验）。

---

## 1. 实验做了什么

### 1.1 参照轨迹

- teacher：`Qwen3-4B-Instruct-2507`，aime24/aime25/amc23，每题 4 条，共 400 条。
- 采样：T=1.0 / top_p=1.0 / top_k=-1，max_tokens=16384，seed=20261124，非 thinking。
- 准确率：aime24 60.0%、aime25 49.2%、amc23 95.6%；平均长度 7.1k/7.1k/3.1k。

### 1.2 候选与分组

- `v*` = teacher 在该位置的 top-1 token；要求 `p_T ≥ 5%`（另有 1% 下限）、`p_base(v*) < 1%`、非 special，且 teacher 参照轨迹在该位置**自己没采样到 v***（`is_observed=0`，避免强制成 no-op）。
- 每条 teacher 轨迹最多 40 个候选。
- 用两个 60 步 fixed 臂在 **teacher prefix** 上的概率分组（阈值 1%）：
  - **G1**：FKL ≥1% 且 RKL <1%（FKL 独有修复，主组）
  - **G2**：两者都 ≥1%
  - **G3**：两者都 <1%（都没修到 1%）
  - **G4**：base 已经 ≥1%（对照；`p_base` 均值 48.8%）
  - （G5 在本次选出的 80 个位置里为空：RKL≥1% 而 FKL<1% 的位置 0 个。）
- 每组按 `p_T` 桶 × 轨迹内相对位置桶分层、round-robin 抽 20 个，共 **80 个位置**（两臂共用同一批位置）。

### 1.3 分支

- prefix：teacher 参照轨迹的 prompt + response[:pos]。
- **forced**：prefix 末尾追加 `v*`，用 fixedfkl60 或 fixedrkl60 续写 **8 条**。
- **natural**：不追加，续写 **16 条**；评测取前 8 条与 forced 对齐。
- 续写参数：T=1.0 / top_p=1.0，max_new=16384；约 20% 命中长度上限。
- `U_force` = 逐位置 (acc_forced − acc_natural)，再对位置平均，question-clustered bootstrap（2000 次）。
- `U_supp` = acc_nat_all − acc_supp（自然样本中首 token ≠ v* 的子集）；`target rate` = 自然样本首 token = v* 的比例。

### 1.4 模型

- 续写模型是 `fixedfkl60` / `fixedrkl60`：fixed pool（`train_64.jsonl`）上训练 60 步的早期臂，**不是**当前最好的 OPD 臂（highkl / FKL-allpos / partial-cov 等）。
- 两臂在同一批 teacher-prefix 状态上都属于分布外评估；G1/G2/G3 的分组也是在 teacher 状态上重新算的，不是训练时的 mask 位置。

---

## 2. P0 主结果（官方表）

### 2.1 continuation = fixedfkl

| 组 | n | acc natural | acc forced | acc supp | U_force | U_supp | target rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | 20 | 42.5% | 45.6% | 41.0% | **+3.1 [−2.4, +8.9]** | +0.2 [+0.0, +0.7] | 2.2% |
| G2 | 20 | 63.1% | 64.4% | 63.6% | +1.2 [−2.0, +5.0] | −0.2 [−1.1, +0.6] | 12.8% |
| G3 | 20 | 36.9% | 41.9% | 36.9% | **+5.0 [+0.7, +10.0]** | +0.0 [+0.0, +0.1] | 0.3% |
| G4 | 20 | 59.4% | 56.9% | 59.1% | −2.5 [−9.4, +3.6] | −3.2 [−9.0, +1.4] (n=17) | 49.1% |
| G1 strict | 16 | 48.4% | 49.2% | 46.6% | +0.8 [−5.5, +7.0] | +0.3 [+0.0, +0.9] | 2.0% |

### 2.2 continuation = fixedrkl

| 组 | n | acc natural | acc forced | acc supp | U_force | U_supp | target rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | 20 | 41.2% | 43.1% | 39.1% | +1.9 [−4.4, +8.1] | +0.0 [+0.0, +0.0] | 0.0% |
| G2 | 20 | 63.1% | 60.6% | 61.5% | −2.5 [−7.2, +0.7] | −0.3 [−0.9, +0.0] | 8.8% |
| G3 | 20 | 41.9% | 37.5% | 37.5% | −4.4 [−13.2, +4.2] | +0.0 [+0.0, +0.0] | 0.0% |
| G4 | 20 | 51.2% | 51.9% | 49.7% | +0.6 [−5.0, +5.6] | −0.1 [−11.9, +7.5] (n=16) | 56.9% |
| G1 strict | 16 | 46.1% | 48.4% | 43.0% | +2.3 [−5.5, +9.4] | +0.0 [+0.0, +0.0] | 0.0% |

### 2.3 FKL − RKL 配对差（同 prefix、同 v*，n=80）

| 组 | n | ΔU_force (FKL−RKL) | ΔU_supp |
|---|---:|---:|---:|
| G1 | 20 | +1.2 [−7.5, +11.8] | +0.2 [+0.0, +0.7] |
| G2 | 20 | +3.8 [−0.6, +9.2] | +0.1 [−0.9, +1.1] |
| G3 | 20 | +9.4 [−1.4, +22.3] | +0.0 [+0.0, +0.1] |
| G4 | 20 | −3.1 [−13.1, +5.9] | −0.5 [−7.9, +9.7] |
| ALL | 80 | **+2.8 [−1.1, +7.1]** | −0.0 [−1.7, +1.9] |

---

## 3. P1：按 base 学生 familiarity 分三层

`F(pos)` = base 学生在 pos 之前所有 teacher response token 上的平均 log-prob；越负 = 学生越"不熟"这条 teacher 前缀。

### continuation = fixedfkl

| 层 | n | mean F | acc natural | acc forced | U_force | U_supp |
|---|---:|---:|---:|---:|---:|---:|
| A_familiar | 27 | −0.428 | 63.4% | 66.2% | +2.8 [−1.1, +8.3] | +0.2 [−0.6, +0.9] (n=25) |
| B_mid | 26 | −0.612 | 64.9% | 64.9% | +0.0 [−5.2, +5.0] | −2.6 [−7.1, −0.1] (n=25) |
| C_unfamiliar | 27 | −0.921 | 23.6% | 25.9% | +2.3 [−0.4, +6.5] | +0.3 [−0.6, +1.7] |

### continuation = fixedrkl

| 层 | n | mean F | acc natural | acc forced | U_force | U_supp |
|---|---:|---:|---:|---:|---:|---:|
| A_familiar | 27 | −0.428 | 63.9% | 63.0% | −0.9 [−8.7, +6.5] | +0.7 [+0.0, +2.3] (n=25) |
| B_mid | 26 | −0.612 | 59.1% | 60.1% | +1.0 [−2.4, +4.9] | −1.0 [−6.3, +4.3] (n=24) |
| C_unfamiliar | 27 | −0.921 | 25.5% | 22.2% | −3.2 [−8.0, +0.4] | +0.0 [+0.0, +0.0] |

G1-only 再分三层后每层只有 5–8 个位置（fkl: A −3.6 / B +10.0 [+2.5, +17.5] / C +4.7 [+0.0, +16.1]），只能当噪声看。

**读法**：familiarity 强烈预测"自然续写能不能做对"（A/B ≈ 64%，C ≈ 24%），但不预测 forced 收益（三层都在 0 附近，无单调性）。"学生越不熟 teacher 前缀、teacher token 越有用"这个假设没有出现。

---

## 4. 补充分析（本地对同一数据重算）

### 4.1 两臂位置完全一致

`fkl` 与 `rkl` 的 80 个 (bench, index, sample, pos) 集合完全相同（candidate_id 集合也相同），因此配对差分是逐位置配对的。

### 4.2 全 80 位置的汇总（官方报告没有给 ALL 行）

- fixedfkl：balanced natural 50.5% → forced 52.2%（+1.7pp）；16 样本 natural 49.8% → forced 52.2%。
- fixedrkl：balanced natural 49.4% → forced 48.3%（−1.1pp）；16 样本 47.1% → 48.3%。
- 本地 question-clustered bootstrap（4000 次）：fkl ALL **+1.7 [−0.5, +4.1]**，rkl ALL **−1.1 [−4.2, +1.8]**。

即：FKL 臂的总体上限被压在 ~+4pp 以内；FKL−RKL 的配对优势约 3pp，但 CI 跨 0。

### 4.3 按 teacher 参照轨迹是否正确拆分（关键）

80 个位置里 49 个在 teacher 正确轨迹上、31 个在错误轨迹上（`ref_correct`）。

| 子集 | n | fkl nat→forced | fkl 位置均值 [CI] | rkl nat→forced | rkl 位置均值 [CI] |
|---|---:|---:|---:|---:|---:|
| teacher 正确 | 49 | 76.9% → 79.3% | +1.3 [−2.1, +4.9] | 73.0% → 74.5% | −1.0 [−5.0, +2.8] |
| teacher 错误 | 31 | 6.9% → 9.3% | +2.4 [+0.0, +5.5] | 6.2% → 6.9% | −1.2 [−7.1, +2.9] |

- teacher 正确轨迹上，学生自然续写已经 73–77%，天花板很低；forced 只有 +1~2pp。
- teacher 错误轨迹上，两边都 ~7%，单个 token 基本救不回来（+2.4pp 的绝对量只有 ~2 个样本翻转）。
- 注意 fkl 的 teacher-wrong CI 下界恰好 +0.0；在 6.9%→9.3% 的基数上这只是 1–2 次翻转，不构成"能修复错误轨迹"的证据。

### 4.4 位置级翻转完全平衡

| 臂 | natural 全错、forced 有对 | natural 有对、forced 全错 | 两边全错 | 至少 1 条 forced 对 | 至少 1 条 natural 对 |
|---|---:|---:|---:|---:|---:|
| fkl | 2 | 2 | 25 | 53/80 | 50/80 |
| rkl | 2 | 2 | 27 | 51/80 | 51/80 |

U_force 的非零单元是 12.5pp 的整数倍（1/8）；fkl 80 个位置里只有 26 个非零、rkl 29 个。

### 4.5 每组非零位置数与符号检验

| 臂 | 组 | 非零 (+/−) | 符号检验 p | 非零值 (pp) |
|---|---|---|---|---|
| fkl | G1 | 9 (+6/−3) | 0.51 | 12.5, 12.5, −12.5, 37.5, 12.5, 12.5, −25, 25, −12.5 |
| fkl | G2 | 5 (+3/−2) | 1.00 | −12.5, 25, 12.5, 12.5, −12.5 |
| fkl | G3 | 5 (+4/−1) | 0.38 | −12.5, 12.5, 50, 12.5, 37.5 |
| fkl | G4 | 7 (+3/−4) | 1.00 | −12.5, 25, −12.5, 12.5, −25, −50, 12.5 |
| rkl | G1 | 8 (+5/−3) | 0.73 | −12.5, −37.5, 25, −12.5, 12.5, 12.5, 25, 25 |
| rkl | G2 | 4 (+1/−3) | 0.63 | −37.5, 12.5, −12.5, −12.5 |
| rkl | G3 | 7 (+2/−5) | 0.45 | −25, 25, 37.5, −12.5, −25, −25, −62.5 |
| rkl | G4 | 10 (+6/−4) | 0.75 | −12.5, 12.5, 25, 12.5, 12.5, −12.5, 12.5, −25, 12.5, −25 |

配对 FKL−RKL 的非零位置 33 个（+18 / −15），符号检验 p=0.73。

**G3 的 FKL +5.0 由 4 个正位置撑起**：`amc23#32 pos=1172`（+50pp，rel=0.19，teacher 正确）、`amc23#36 pos=705`（+12pp，rel=0.21，teacher 错误）、`aime24#4 pos=2243`（+12pp，rel=0.14，teacher 正确）、`aime24#25 pos=5794`（+38pp，rel=0.60，teacher 错误）；另有一个 −12pp。其中两个正位置在轨迹前 20% —— 早期 token 的杠杆可能更大，但样本太少，只能作为假设。

### 4.6 局部修复幅度不预测结果收益

- 逐位置 Spearman(U_force, ΔF) ≈ +0.01（fkl）/ −0.08（rkl）；Spearman(U_force, ΔF−ΔR) ≈ +0.06 / −0.06。
- 配对差分：Spearman(ΔU_force, ΔF−ΔR) = **−0.01**（n=80）；对 p_T 为 −0.09；对 F(pos) 为 +0.04~+0.09。
- G1 的局部修复本身是真实的：p(v*) 0.47% → 2.17%（FKL），RKL 0.53%；中位 ΔF=1.21 nats、ΔR=0.10。但这么大的局部变化对最终答案没有可测收益。

### 4.7 "自然样本是否恰好生成 v*"不预测成功

- G1/G3 的 target rate 只有 2.2%/0.3%（rkl 为 0.0%），U_supp 在这些组结构上接近 0，没有信息量。
- G2（12.8%）U_supp = −0.2pp [−1.1, +0.6]；G4（49–57%）U_supp = −3.2pp [−9.0, +1.4]（fkl）/ −0.1pp（rkl）。
- 即：自然轨迹里"这一步是否走了 teacher top-1"与最终是否正确几乎无关；在 G4 里甚至略负。

### 4.8 统计功效

- 单位置：8 vs 8 样本，p≈0.5 时差值 SD ≈ 25pp。
- 每组 20 个位置 → 均值 SE ≈ 5.6pp（cluster 后约 5–6pp，与官方 CI 宽度一致）。
- 全 80 位置 → SE ≈ 1.4–1.6pp（iid），cluster CI 约 ±3pp。
- 结论：本设计只能可靠检测 **≥10pp** 的组级效应；+3pp 的观测既不能确认也不能排除 +9pp。
- 多重比较：4 组 × 2 臂 + strict + P1 三层 + 配对，未校正；唯一不跨 0 的 G3 格子不构成证据。

### 4.9 natural/forced 不是样本级配对

natural 用 n=16、forced 用 n=8，且两臂独立请求。检查：natural 前 8 个样本里首 token 恰好 = v* 的共 106 个 (位置, 样本) 对；把它们与 forced 同序号样本逐 token 比较，**0 个**完全相同。说明两臂的随机流没有对齐（即使 prefix 在首 token 后相同）。因此逐位置 U_force 包含独立重采样的方差，是当前噪声大的直接原因之一。

### 4.10 轨迹内位置

- fkl：early（rel<0.33）+6.0pp（n=27）、mid +0.5、late −1.4；Spearman(u, rel_pos) = −0.25。
- rkl：early +1.9、mid −4.8、late −0.5；Spearman = −0.05。
- 配对 dU：early +4.2、mid +5.3、late −0.9（各 n≈27）。
- 方向不一致、CI 未算，不能当结论；只能说"若有效应，可能集中在前段"值得下次预注册检验。

---

## 5. 与旧实验的关系

- `exploration_20261122` STAGE0 是同一套 G1–G4 + forced/natural 设计，但用的是 **base 学生自己的轨迹**、每位置 4 样本：G1 U_force = −3.75 [−11.25, +3.75]，G3 = −5.00，G4 = +2.50。
- 本次 teacher prefix、8 样本：G1 = +3.1，G3 = +5.0，G4 = −2.5。
- **同一组名在两套 prefix 分布下符号翻转**，且两次的 CI 都跨 0 —— 这本身就是"U_force 在 ±5pp 量级是噪声"的证据，和旧报告把 G1 判为 "Case C（局部概率）" 的结论一致。
- 与 "局部 KL ≠ 能力" 系列（dyn_asym_top10、kl_entropy_fixed_positions、partial_cov、lowkl 等）方向一致：局部概率修复的幅度和 benchmark 收益不是一回事。

---

## 6. 局限（按重要性）

1. **功效不足**：每组 20 位置 × 8 样本，组级只能看 ≥10pp；当前 ±5.6pp 的 CI 无法区分 0 和 +9pp。
2. **续写臂是 60 步 fixed-pool 早期臂**，不是当前最好的 OPD 臂；G1/G2/G3 标签也是在 teacher 状态上重算的分布外分组。结论不能直接外推到 highkl / FKL-allpos / TIDE 等臂。
3. **31/80 位置在 teacher 错误轨迹上**，这些位置 natural 只有 ~7% 成功率，天花板使 forced 收益不可见；teacher 正确轨迹上又有 73–77% 的天花板。真正可测的"中间带"很小。
4. **单 token 干预 ≠ 参数训练**：强制 v* 是单状态硬干预，模型后续可以"洗掉"；参数级修复可能在多个状态上累积/泛化。本实验只否定了"单状态直接收益很大"，没有否定"参数级训练有价值"。
5. **forced 与 natural 未做样本级配对**（见 4.9），噪声被放大；同 seed 的 common-random-numbers 设计可以把单位置方差显著压低。
6. **v* 是 teacher 的 argmax，不是 teacher 实际采样的 token**（`is_observed=0` 排除了实际采样到 v* 的位置）。teacher 在 T=1 下 top-1 概率平均只有 43–63%，"teacher 意图"用 argmax 近似，可能低估/错位。
7. 选择限制：`p_T ≥ 5%`、每轨迹 ≤40 候选、排除 special/observed；80 个位置来自 51 个问题、80 条不同轨迹，组内问题聚类 15–17 个。
8. 长度/截断：natural 平均 5.6–7.6k token，~20% 截断；forced 与 natural 的截断率接近，但长尾会稀释正确率差异。

---

## 7. 建议的下一步

1. **若要把这条线做实**：每组 100+ 位置、每位置 16 样本，并用同 seed/共享随机流配对 natural 与 forced（或直接对每个 (位置, 样本) 发单条请求）；这样组级 SE 可降到 ~2pp，才配得上"局部 repair 值不值"这个问题。
2. **换问题**：与其测"单 token 强制"，不如测"span 级 teacher forcing"（连续 k 个 teacher token）或"整条 teacher 轨迹的学生续写正确率"。单 token 在 7k token 的推理链里本来就可能被冲掉。
3. **与能力指标对齐**：如果目标是解释 benchmark 差异，直接比较 fixedfkl vs fixedrkl 在 held-out 整轨迹上的 pass@1/pass@4（已有），以及训练臂在各自 mask 位置上的"修复率 × 该位置的实际访问率"，比单状态反事实更接近能力。
4. **预注册分层**：把"前 1/3 位置"和"teacher 正确轨迹"作为预先声明的子组，而不是事后从 20 个位置里挑 4 个正例。

---

## 8. 附：文件与复现

- 官方报告：`analysis/TEACHER_PREFIX_CF.md`（本报告第 2、3 节的表）
- 原始记录：`analysis/teacher_prefix_cf.json`
- 选择：`counterfactual/fixedfkl/selection.jsonl`、`counterfactual/fixedrkl/selection.jsonl`
- 分支：`counterfactual/fixedfkl/branches_fixedfkl.jsonl`、`counterfactual/fixedrkl/branches_fixedrkl.jsonl`（各 1920 行 = 80 × 24）
- 参照：`rollouts/teacher/{aime24,aime25,amc23}.jsonl`（400 行）
- 候选：`candidates/candidates_base.jsonl`（21,247 行）、`candidates/manifest.json`
- familiarity：`familiarity.jsonl`（46MB）
- 运行日志：`log_rollouts_candidates.log`、`log_branches_fkl.log`、`log_branches_rkl.log`、`log_analyze.log`
- 运行脚本：`scripts/colab/run_p0_p1_teacher_prefix.sh`
- 分支生成：`scripts/analysis/run_counterfactual_branches.py`
- 分析：`scripts/analysis/analyze_teacher_prefix_cf.py`
