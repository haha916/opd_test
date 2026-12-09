# 学生熵 × 教师熵 × RKL/FKL 连续地图（2026-11-27）

## 口径

- 数据：`outputs/long_run_20261112/rkl/step_0001.npz`（base student，训练前 step 1），64 条固定轨迹，86,803 个位置。
- RKL = KL(p_S || p_T)，FKL = KL(p_T || p_S)，H_S / H_T 为学生 / 教师熵；全部在 student∪teacher top-60 token 上重归一化后计算。
- 横轴 H_S、纵轴 H_T 都是连续的，**没有高/低阈值**；颜色是每个熵 bin 内的平均 KL。bin 只是显示分辨率（近零处更细），不是语义切分。
- 每个 bin 内位置数 <10 时留白（均值不稳定）；图 1 的颜色在 6 nats 处饱和（colorbar 顶端箭头）。

## 图

1. `fig1_entropy_rkl_fkl_maps.png`：(a) 平均 RKL、(b) 平均 FKL 在 (H_S, H_T) 平面上的地图，共享对数色标。
2. `fig2_density_and_rkl_vs_fkl.png`：(c) 位置联合密度；(d) 逐位置 RKL vs FKL（log-log hexbin，虚线 y=x）。
3. `fig3_fkl_over_rkl_balance.png`：逐 bin 的 log10(mean FKL / mean RKL)，蓝=RKL 更大、红=FKL 更大、灰=平衡。
4. `fig4_3d_fullrkl_drop.png`：全 RKL 500 步的三维图；(a) 高度=base RKL、颜色=RKL 绝对降幅；(b) 高度=base FKL、颜色=FKL 绝对降幅。
5. `fig5_3d_fullfkl_drop.png`：全 FKL 500 步，版式同 fig4。
6. `fig6_scatter_fullrkl_drop.png`：全 RKL 的 3D 散点图（每个位置一个点）；左 RKL、右 FKL。
7. `fig7_scatter_fullfkl_drop.png`：全 FKL 的 3D 散点图，版式同 fig6。
8. `fig8_scatter2d_fullrkl_drop.png`：全 RKL 的 2D 投影散点（x=H_S, y=H_T，颜色=绝对降幅，点大小∝log base KL）。
9. `fig9_scatter2d_fullfkl_drop.png`：全 FKL 的 2D 投影散点，版式同 fig8。
10. `fig10_split_fullrkl.png`：全 RKL 下把 KL 下降（蓝）和 KL 上升（红）分成四格（2×2：RKL/FKL × 下降/上升）。
11. `fig11_split_fullfkl.png`：全 FKL 的同款四格。
12. `fig12_split3d_fullrkl.png`：全 RKL 的 3D 红蓝分开版（2×2，三轴为 H_S / H_T / log KL）。
13. `fig13_split3d_fullfkl.png`：全 FKL 的 3D 红蓝分开版。

## 关键读数

- **大部分位置在对角线附近且 KL 很低**：|H_S − H_T| < 0.1 的位置占 62,911 / 86,803 = 72.5%，平均 RKL 和 FKL 都是 0.06。
- **RKL 的翼在“学生宽、教师尖”**：H_S ≥ 0.5、H_T < 0.5 的 3,970 个位置，平均 RKL 1.84 vs FKL 0.77；最热的 bin 在 H_S 1.0–1.25、H_T 0–0.01，平均 RKL 7.03（n=15，稀疏 bin）。
- **FKL 的翼在“学生尖、教师宽”**：H_S < 0.5、H_T ≥ 0.5 的 4,974 个位置，平均 FKL 2.70 vs RKL 0.96；最热的 bin 在 H_S 0–0.01、H_T 1.5–1.8，平均 FKL 12.96（n=21）。
- **双高区两侧接近平衡**：H_S,H_T ≥ 0.5 的 10,509 个位置，平均 RKL 1.26 / FKL 1.37。这也是 8,976 个 broad_broad（RKL>0.2 时）所在的核心。
- **双低区不是完全无结构**：H_S,H_T < 0.5 的 67,350 个位置平均只有 0.09/0.09，但其中 (0.2,0.2) 附近有一小撮“双尖但尖在不同 token”的位置（16 格分析里的 `S0R1F1T0`，2,331 个，RKL≈FKL≈2.2），bin 均值会被周围大量近零位置稀释，需结合图 2(d) 的尾部看。
- **RKL/FKL 的关系**：全局 Spearman = 0.985、逐位置 FKL/RKL 中位数 = 1.00；但只有 58% 的 active 位置（任一 KL >1e-4，共 43,636 个）落在 ×3 以内。也就是说“活跃位置几乎一样，但两侧的权重不同”：RKL 偏向高 H_S/低 H_T 翼，FKL 偏向低 H_S/高 H_T 翼，双高区基本重合。
- 图 3 的比值范围是 −0.79 ~ +0.94 dex（约 RKL 大 6 倍 ~ FKL 大 9 倍）；FKL=RKL 的等值线整体落在 H_S = H_T 略偏上（同样学生熵下，教师熵要稍大才打平），低熵端从原点附近抬起。

## 三维图（fig4/fig5）

- 版式：一个训练两张图，左 RKL、右 FKL。**高度 = log10(1 + base KL)**（训练前的地形），**颜色 = 绝对降幅 KL₁ − KL₅₀₀（nats，对数色标）**；红 = KL 反而变大；每个 bin <30 个位置时留白。
- 两张训练图看起来几乎一样，这是数据本身的结果：逐 bin 比较 full-RKL 与 full-FKL 的降幅，RKL 的中位差只有 **+0.08 nats**、FKL 只有 **−0.10 nats**，最大差 <0.3 nats。全 RKL / 全 FKL 在高 KL 的翼上做的几乎是同一件事。
- 全局 KL 总量的差别（全 RKL 的 RKL 16396 vs 全 FKL 23260）主要来自**低 KL 背景**：那里 base KL 小、曲面几乎是平的、颜色也淡，三维图里看不出来；需要看 16 格分析里 R0F0 大格（61,251 个位置）的残差（全 RKL 0.19 / 全 FKL 0.27）。
- 也就是说：三维图适合看“高 KL 地形 + 修复量”，不适合看两种训练的细微差别；后者用 16 格/残差表更清楚。

## 三维散点图（fig6/fig7）

- x=H_S、y=H_T、z=log10(1+base KL)；颜色=绝对降幅 KL₁−KL₅₀₀（裁剪到 −0.5~3 nats）；点大小 ∝ log base KL。
- **每个熵 bin（14×14 H_S×H_T 网格）最多随机取 20 个点**，避免低熵/高密度区把图压满；active = base KL ≥ 0.2。图的样本量约 2,700（全量 active 19,021/19,334；标题里给样本 n）。
- 读法：大点集中在两条脊（RKL 脊高 H_S/低 H_T，FKL 脊低 H_S/高 H_T），颜色大多是深蓝（KL 下降）；**低 H_T/低 H_S 的一层红点是 KL 变大的位置**，对应训练把 KL 重新分配到原本匹配的位置。两种训练的散点仍然几乎一样。

## 二维投影散点（fig8/fig9）

- 把上面的点投影到 (H_S, H_T) 平面，不画 z 轴：颜色仍是绝对降幅（−0.5~3 nats，蓝=下降、红=上升），点大小仍是 ∝ log base KL。
- 和 3D 版一样按 14×14 bin 每格最多 20 个点采样（样本约 2,700），所以每个熵区间贡献大致相同。
- 比 3D 散点好读：能直接看到 active 点覆盖整个熵平面、两条脊上的点更大更深；低熵/低教师熵区域有红点。

## 红蓝分开（fig10/fig11）

只画 active 位置（base KL ≥ 0.2），**每个 bin 最多随机取 20 个（蓝）/ 10 个（红）点**；颜色 = |Δ|（nats，log），点大小 ∝ log base KL。标题里给样本 n / 全量 n。

下面的计数是**全量**（图上按每 bin 上限采样，样本量见标题）。

| 训练 | 指标 | 下降（蓝） | 上升（红） | 红组 low-low 占比 | 红组平均 base KL | 蓝组平均 base KL |
|---|---|---:|---:|---:|---:|---:|
| 全 RKL | RKL | 17,737 (93.2%) | 1,284 (6.8%) | 16% | 0.64 | 1.67 |
| 全 RKL | FKL | 17,732 (91.7%) | 1,602 (8.3%) | 16% | 0.77 | 1.96 |
| 全 FKL | RKL | 17,156 (90.2%) | 1,865 (9.8%) | 16% | 0.63 | 1.70 |
| 全 FKL | FKL | 18,141 (93.8%) | 1,193 (6.2%) | 18% | 0.57 | 1.95 |

- **切掉 KL<0.2 后，红组从 10–15% 缩到 6–10%**：全 RKL 的 RKL 上升 6.8%、FKL 8.3%；全 FKL 的 RKL 9.8%、FKL 6.2%。之前 0.05 阈值下的大部分红点确实是低 KL 背景。
- **红组仍然是“低 KL 边缘”**：红组平均 base KL 只有 0.57–0.77，蓝组 1.67–1.96。但 red 的 low-low 占比只比蓝组高一点（16–18% vs 13–14%）——在 ≥0.2 之后，“红=低熵”已经不是主要特征，主要是“红=刚过 0.2 的低 KL 位置”。
- **方向性**：全 RKL 把 RKL 上升压到 6.8%（全 FKL 下是 9.8%）；全 FKL 把 FKL 上升压到 6.2%（全 RKL 下是 8.3%）。匹配的 loss 减少自己指标的红点。
- 红组 |Δ| 中位 0.41–0.80 nats，蓝组 0.92–1.01 nats；上升幅度整体小于下降幅度。

## 3D 红蓝分开（fig12/fig13）

- 版式同 fig10/fig11，但用 3D：x=H_S、y=H_T、z=log10(1+base KL)。
- 这一版用**固定红/蓝**区分组（蓝=下降，红=上升），不再用颜色深浅编码幅度；**点大小 ∝ log(1+|Δ|)**，因此大幅变化（无论正负）会以较大的点出现。每个 bin 最多取 20（蓝）/ 10（红）个点，样本量在标题里。
- 读法：
  - 蓝色点铺满高熵、高 z 的区域，最大的蓝点集中在两条脊上（KL 大且降得多）。
  - 红色点主要贴在地板（低 z，base KL 0.2–1 的边缘）和较低的熵区；大部分红点很小（|Δ| 小），少数大红点是低 KL 边缘里上升幅度较大的位置。切掉 KL<0.2 后，红色不再集中在 low-low（只占 16–18%），而是散在低 z 的 active 边缘。
  - 两条脊（高 H_S/低 H_T 与低 H_S/高 H_T）几乎没有红点——高 KL 的位置基本都被修掉了。

## 复现

```bash
python scripts/analysis/plot_entropy_kl_maps.py
python scripts/analysis/plot_entropy_kl_3d.py
```
