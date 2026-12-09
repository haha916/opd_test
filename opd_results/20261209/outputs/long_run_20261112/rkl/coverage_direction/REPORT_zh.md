# RKL 降幅与方向性覆盖质量（reference full-RKL 500 步）

数据：`outputs/long_run_20261112/rkl/step_0001.npz` → `step_0500.npz`，按 `(traj,pos)` 对齐；union 近似 RKL；只取 **RKL1>0.2** 的 19,021 个位置。相对降幅 `rel=(RKL1-RKL500)/RKL1`。

## 定义

- **学生覆盖教师**：`covT_S(τ) = Σ_v p_T(v)·1[p_S(v)>τ]`（教师的质量落在学生也认为 >τ 的 token 上）。
- **教师覆盖学生**：`covS_T(τ) = Σ_v p_S(v)·1[p_T(v)>τ]`（学生的质量落在教师也认为 >τ 的 token 上）。
- **共同支持质量**：`overlap = Σ_v min(p_S(v), p_T(v))`（两分布的公共质量，1−TV）。
- **方向不对称**：`asym = covT_S − covS_T`。
- 主阈值 τ=5%，1% 结果一致。

## 相关性（RKL1>0.2）

| 量 | Spearman | 偏相关（控 RKL1） | 偏相关（控 RKL1,H_T,H_S） | 再控另一方向 |
|---|---:|---:|---:|---:|
| covT_S(5%) | **+0.338** | +0.437 | **+0.195** | **+0.211** |
| covS_T(5%) | **−0.238** | −0.157 | **−0.069** | **−0.107** |
| overlap | +0.098 | +0.447 | **+0.284** | **+0.242**（再控两方向） |
| asym = covT_S−covS_T | **+0.420** | — | — | — |
| H_T | −0.362 | −0.376 | — | — |
| RKL1 | +0.186 | — | — | — |

## 2×2 联合分层（5% 阈值，按各自中位数切）

中位数：covT_S=0.803，covS_T=0.831。

| | covS_T low | covS_T high |
|---|---:|---:|
| **covT_S low** | n=4,671；mean 0.362 / med 0.380 / ≥50% 39.3% | n=4,840；**mean 0.151 / med 0.104 / ≥50% 14.9%** |
| **covT_S high** | n=4,840；**mean 0.556 / med 0.713 / ≥50% 68.2%** | n=4,670；mean 0.389 / med 0.562 / ≥50% 53.8% |

同样的排序在 H_T low/high 分层内都成立：H_T low 时 Thigh+Slow 是 0.616/0.780/74.9%，Tlow+Shigh 是 0.190/0.073/17.1%；H_T high 时分别是 0.377/0.485/48.3% 和 0.132/0.120/13.8%。

`asym` 五分位（从低到高）的 ≥50% 比例：15.5% → 25.3% → 47.2% → 62.4% → **69.6%**；mean 0.181 → 0.198 → 0.364 → 0.490 → 0.588。单调。

## 预测“好修复”（rel≥0.5）的 5 折 CV AUC

| 特征 | AUC |
|---|---:|
| RKL1 + H_T + H_S（base） | 0.7448 ± 0.0076 |
| base + covT_S | 0.7665 ± 0.0057 |
| base + covS_T | 0.7446 ± 0.0075 |
| base + covT_S + covS_T | 0.7675 ± 0.0059 |
| base + covT_S + covS_T + overlap | **0.7806 ± 0.0069** |
| base + asym + overlap | 0.7756 ± 0.0070 |

## 结论

1. **不是单纯“共同支持/对称 overlap”**：连续 Jaccard 的 Spearman 只有 −0.05，overlap 原始相关只有 +0.10。对称重叠本身很弱。
2. **两个方向都有关系，但符号相反**：学生覆盖教师（covT_S）越高，RKL 降幅越大；教师覆盖学生（covS_T）越高，降幅反而越小。两者独立偏相关约 +0.21 / −0.11。
3. **最好的联合情形是“学生覆盖教师高 + 教师覆盖学生低”**：Thigh+Slow，5% 阈值下 mean 0.556 / median 0.713 / ≥50% 68.2%。最差是反过来：Tlow+Shigh，mean 0.151 / median 0.104 / ≥50% 14.9%。
4. **overlap 是二级但独立的信号**：原始相关弱，但控制 RKL/熵/两方向后偏相关 +0.242；加入模型把 AUC 从 0.7675 提到 0.7806。它衡量的是“已经共享的质量”，和方向不对称（asym 与 overlap 相关仅 0.088）互补。
5. 直观解释：学生已经有教师的高概率 token（covT_S 高），但有质量浪费在教师不认可的 token 上（covS_T 低）→ 只需把多余质量搬到教师 token，RKL 容易大降。反过来，学生当前 token 教师认可，但教师的其他模式学生没有覆盖（covT_S 低）→ 需要把质量抬到当前 p_S≈0 的 token，RKL 难降。两者都覆盖（Thigh+Shigh）时分布已较接近，降幅中等。

## 与 2026-11-11 50 步 support overlap 分析的关系

旧分析（`outputs/multiquery_fixed_20261109/support_overlap_20261111`）发现“完全重合 J=1 比部分重合修复快”，并警告连续 Jaccard 的 partial 方向相反。这里不矛盾：J=1（接近 Thigh+Shigh）确实好于最差的部分重合（Tlow+Shigh），但**最好的不是完全重合，而是方向不对称的 Thigh+Slow**。旧结论是粗粒度二值对比；新结果给出更细的方向结构。

产物：`coverage_direction_analysis.json`；分析脚本内联（step1/step500 union + sklearn CV）。

## 与 partial-cov 的关系（2026-11-17 补充）

“学生覆盖教师高 + 教师覆盖学生低”单元格 vs `outputs/partial_cov_20261116` 的 3,250 个 partial-cov 位置：

| 阈值 | 单元格 n | 与 partial-cov 重叠 | 占单元格 | 占 partial-cov | 单元格 step1 全覆盖 | partial-cov step1 全覆盖 |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 4,892 | 614 | 12.6% | 18.9% | **81.7%** | **8.9%** |
| 5% | 4,840 | 1,010 | 20.9% | 31.1% | **67.5%** | **8.9%** |

partial-cov 在 2×2 里的分布（5% 阈值）：Tlow+Slow **44.2%**、Tlow+Shigh 11.2%、Thigh+Slow 31.1%、Thigh+Shigh 13.6%；1% 阈值：Tlow+Slow **52.7%**、Tlow+Shigh 19.0%、Thigh+Slow 18.9%、Thigh+Shigh 9.4%。

所以：

- **不是主要同一批位置**。单元格里只有 12.6–20.9% 是 partial-cov；partial-cov 里只有 18.9–31.1% 落在单元格。
- **时间点和覆盖含义不同**：单元格描述 **step1**“教师质量几乎全覆盖、学生有额外质量落在教师不认可的 token 上”，step1 全覆盖 67.5–81.7%；partial-cov 描述 **step500 仍留 1% 教师缺口**，step1 只有 8.9% 全覆盖、平均未覆盖质量 0.219。
- **纠正措辞**：上面 2×2 的 `Tlow+Slow` 是**相对中位数**的标签，不代表绝对“互相覆盖都差”。partial-cov 的绝对覆盖率仍然很高：1% 阈值下 covT 均值 0.752 / 中位 0.877，covS 均值 0.699 / 中位 0.805；62.9% 的 covT≥0.8。它是“大部分教师质量已覆盖、但至少一个 >1% token 仍未覆盖”的**部分覆盖**型，不是“两边覆盖都差”。Thigh+Slow 只占 partial-cov 的 19–31%。
- partial-cov 落在单元格内的子集覆盖率更高：1% 阈值下 cell 内 614 个，covT(1%) 均值 0.976、step1 全覆盖 31.3%；cell 外 2,636 个，covT 0.699、全覆盖 3.7%。所以单元格只抓到了 partial-cov 里“覆盖已经很高、但还差一个 token”的那部分，不是全部。
- 单元格与 balanced 重叠更多：1% 时 42.0% 的 balanced 在单元格里，5% 时 50.4%。

## 连续教师概率 vs 二值覆盖率（2026-11-17 补充）

“学生高概率 token 在教师分布里的概率” 的几种连续版本，和覆盖率对比；RKL1>0.2，相对降幅，5 折 CV AUC 的目标是 rel≥0.5。base = RKL1+H_T+H_S（AUC 0.7448）。

| 特征 | Spearman | 控 RKL1 | 控 RKL1,H_T,H_S | base+特征 AUC |
|---|---:|---:|---:|---:|
| pT at student top1 | +0.115 | +0.329 | +0.172 | 0.7562 |
| pT mass on student top3 | +0.249 | +0.320 | +0.056 | 0.7501 |
| pT mass on student top5 | +0.226 | +0.281 | −0.019 | 0.7450 |
| pT mass on student top10 | +0.198 | +0.241 | −0.075 | 0.7452 |
| pT mass on pS>1% | +0.331 | +0.388 | +0.113 | 0.7555 |
| **pT mass on pS>5%** | **+0.338** | **+0.437** | **+0.195** | **0.7665** |
| **inner ΣpS·pT** | +0.149 | +0.418 | **+0.245** | **0.7668** |
| negCE ΣpS·log pT | −0.160 | +0.010 | +0.031 | 0.7448 |
| covS_T 1%（反方向） | −0.287 | −0.228 | −0.154 | 0.7530 |
| overlap Σmin | +0.098 | +0.447 | +0.284 | 0.7667 |

组合（5 折 CV AUC）：

| 特征 | AUC |
|---|---:|
| base | 0.7448 |
| base + covT5 + covS1 + overlap | **0.7810** |
| base + pT(top1) + covT5 + covS1 + overlap | 0.7802 |
| base + inner | 0.7668 |
| base + inner + overlap | 0.7667 |
| base + pT(top1) + inner + overlap | 0.7673 |
| base + pT(top3) + inner + covS1 + overlap | 0.7752 |

结论：

- 连续量**单变量**确实比二值 top-k 覆盖更稳：`inner` / `pT mass on pS>5%` 的 AUC≈0.767，高于 base 0.745；`pT at top1` 0.756。
- 但它**没有超过**最好的方向性覆盖组合：`covT5 + covS1 + overlap` 0.7810；再加 `pT(top1)` 反而 0.7802（无增益）。
- `pT mass on pS>5%` 本身就是“教师质量落在学生 >5% 支持上”的连续质量，和 `covT_S(5%)` 完全同义；真正无阈值的 `inner ΣpS·pT` 和 `overlap` 高度冗余，单独好、组合不额外加分。
- `pT at student top1` 是单 token 版本，控 RKL1 后相关不弱（+0.329），但控熵后掉到 +0.172，且加进覆盖组合无增益。
- `negCE ΣpS·log pT` 与 RKL/熵机械相关，raw 负相关，控后接近 0，不能当独立特征。
