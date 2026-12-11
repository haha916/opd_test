#!/usr/bin/env python
"""Generate the 2026-11-28 balanced 8-arm experiment report (Chinese).

Reads the merged eval arrays and writes
``outputs/bal_quad_20261128/REPORT_zh.md``.

Usage:
  python -I scripts/analysis/make_bal_quad_report.py
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/bal_quad_20261128"
TASK = REPO / "tasks/balanced_quadrants_20261128"
OUT = ROOT / "REPORT_zh.md"

ARMS = [
    ("HH-RKL", "hh_rkl", "rkl", "HH", "bal_rkl_match_HH"),
    ("HH-FKL", "hh_fkl", "fkl", "HH", "bal_fkl_match_HH"),
    ("HL-RKL", "hl_rkl", "rkl", "HL", "bal_rkl_match_HL"),
    ("HL-FKL", "hl_fkl", "fkl", "HL", "bal_fkl_match_HL"),
    ("LH-RKL", "lh_rkl", "rkl", "LH", "bal_rkl_match_LH"),
    ("LH-FKL", "lh_fkl", "fkl", "LH", "bal_fkl_match_LH"),
    ("LL-RKL", "ll_rkl", "rkl", "LL", "bal_rkl_match_LL"),
    ("LL-FKL", "ll_fkl", "fkl", "LL", "bal_fkl_match_LL"),
]
QUADS = ["HH", "HL", "LH", "LL"]

POS = np.load(TASK / "positions.npz")
TEACH = np.load(ROOT / "eval/teacher_position_kl.npz")
HOLD = np.load(ROOT / "eval/holdout_position_kl.npz")
POOL = np.load(ROOT / "eval/pool_position_kl.npz")


def qmask(hs, ht, q):
    if q == "HH":
        return (hs >= 1) & (ht >= 1)
    if q == "HL":
        return (hs >= 1) & (ht < 1)
    if q == "LH":
        return (hs < 1) & (ht >= 1)
    return (hs < 1) & (ht < 1)


def mean(x, m):
    return float(x[m].mean())


def rel(base, arm, m):
    b = mean(base, m)
    return (b - mean(arm, m)) / b * 100.0


def fp(x):
    if abs(x) < 0.05:
        return "0.0%"
    return f"{x:+.1f}%"


def fmt_abs(x):
    if abs(x) < 0.00005:
        return "0.0000"
    return f"{x:+.4f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Load teacher / holdout arrays
# ---------------------------------------------------------------------------
t_hs = TEACH["hs_base"].astype(np.float64)
t_ht = TEACH["ht_base"].astype(np.float64)
t_r0 = TEACH["rkl_base"].astype(np.float64)
t_f0 = TEACH["fkl_base"].astype(np.float64)

h_hs = HOLD["hs_base"].astype(np.float64)
h_ht = HOLD["ht_base"].astype(np.float64)
h_r0 = HOLD["rkl_base"].astype(np.float64)
h_f0 = HOLD["fkl_base"].astype(np.float64)

p_hs = POS["hs"].astype(np.float64)
p_ht = POS["ht"].astype(np.float64)
p_r0 = POOL["rkl_base"].astype(np.float64)
p_f0 = POOL["fkl_base"].astype(np.float64)

# ---------------------------------------------------------------------------
# Position sets
# ---------------------------------------------------------------------------
overlap_rows = []
base_rows = []
for q in QUADS:
    a = POS[f"bal_rkl_match_{q}"].astype(bool)
    b = POS[f"bal_fkl_match_{q}"].astype(bool)
    na, nb = int(a.sum()), int(b.sum())
    inter = int((a & b).sum())
    union = int((a | b).sum())
    overlap_rows.append([
        q, na, nb, inter,
        f"{inter / na * 100:.1f}%",
        f"{inter / union * 100:.1f}%",
        union,
    ])
    base_rows.append([
        q,
        f"{POS['rkl'][a].mean():.2f} / {POS['fkl'][a].mean():.2f}",
        f"{POS['rkl'][b].mean():.2f} / {POS['fkl'][b].mean():.2f}",
    ])

# ---------------------------------------------------------------------------
# Teacher / holdout overall
# ---------------------------------------------------------------------------
t_overall_rows = []
h_overall_rows = []
for label, key, loss, quad, flag in ARMS:
    ra = TEACH[f"rkl_{key}"].astype(np.float64)
    fa = TEACH[f"fkl_{key}"].astype(np.float64)
    t_overall_rows.append([
        label,
        f"{t_r0.mean():.4f} → {ra.mean():.4f}",
        fp(rel(t_r0, ra, np.ones_like(t_r0, bool))),
        f"{t_f0.mean():.4f} → {fa.mean():.4f}",
        fp(rel(t_f0, fa, np.ones_like(t_f0, bool))),
    ])
    rah = HOLD[f"rkl_{key}"].astype(np.float64)
    fah = HOLD[f"fkl_{key}"].astype(np.float64)
    h_overall_rows.append([
        label,
        fp(rel(h_r0, rah, np.ones_like(h_r0, bool))),
        fp(rel(h_f0, fah, np.ones_like(h_f0, bool))),
    ])

# ---------------------------------------------------------------------------
# Teacher target vs non-target
# ---------------------------------------------------------------------------
t_tn_rows = []
for label, key, loss, quad, flag in ARMS:
    ra = TEACH[f"rkl_{key}"].astype(np.float64)
    fa = TEACH[f"fkl_{key}"].astype(np.float64)
    target = qmask(t_hs, t_ht, quad) & (t_r0 > 0.2)
    non = ~target
    t_tn_rows.append([
        label,
        int(target.sum()),
        f"{fp(rel(t_r0, ra, target))} / {fp(rel(t_f0, fa, target))}",
        f"{fp(rel(t_r0, ra, non))} / {fp(rel(t_f0, fa, non))}",
    ])

# ---------------------------------------------------------------------------
# Teacher non-target decomposition: high-KL vs low-KL
# ---------------------------------------------------------------------------
t_dec_rows = []
for label, key, loss, quad, flag in ARMS:
    ra = TEACH[f"rkl_{key}"].astype(np.float64)
    fa = TEACH[f"fkl_{key}"].astype(np.float64)
    target = qmask(t_hs, t_ht, quad) & (t_r0 > 0.2)
    non = ~target
    low = non & (t_r0 <= 0.2)
    high = non & (t_r0 > 0.2)
    t_dec_rows.append([
        label,
        f"{int(high.sum()):,}",
        f"{fmt_abs(mean(ra, high) - mean(t_r0, high))} / {fmt_abs(mean(fa, high) - mean(t_f0, high))}",
        f"{fmt_abs(mean(ra, low) - mean(t_r0, low))} / {fmt_abs(mean(fa, low) - mean(t_f0, low))}",
        f"{fmt_abs(mean(ra, non) - mean(t_r0, non))} / {fmt_abs(mean(fa, non) - mean(t_f0, non))}",
        f"{fp(rel(t_r0, ra, non))} / {fp(rel(t_f0, fa, non))}",
    ])

# ---------------------------------------------------------------------------
# Teacher high-KL non-target by quadrant (relative %)
# ---------------------------------------------------------------------------
t_matrix_rows = []
for label, key, loss, quad, flag in ARMS:
    ra = TEACH[f"rkl_{key}"].astype(np.float64)
    fa = TEACH[f"fkl_{key}"].astype(np.float64)
    cells = []
    for q in QUADS:
        if q == quad:
            cells.append("—")
            continue
        m = qmask(t_hs, t_ht, q) & (t_r0 > 0.2)
        cells.append(f"{fp(rel(t_r0, ra, m))} / {fp(rel(t_f0, fa, m))}")
    t_matrix_rows.append([label] + cells)

# ---------------------------------------------------------------------------
# Pool: selected vs other, high/low decomposition
# ---------------------------------------------------------------------------
p_sel_rows = []
for label, key, loss, quad, flag in ARMS:
    ra = POOL[f"rkl_{key}"].astype(np.float64)
    fa = POOL[f"fkl_{key}"].astype(np.float64)
    sel = POS[flag].astype(bool)
    other = ~sel
    o_high = other & (p_r0 > 0.2)
    o_low = other & (p_r0 <= 0.2)
    p_sel_rows.append([
        label,
        f"{fp(rel(p_r0, ra, sel))} / {fp(rel(p_f0, fa, sel))}",
        f"{fmt_abs(mean(ra, o_high) - mean(p_r0, o_high))} / {fmt_abs(mean(fa, o_high) - mean(p_f0, o_high))}",
        f"{fmt_abs(mean(ra, o_low) - mean(p_r0, o_low))} / {fmt_abs(mean(fa, o_low) - mean(p_f0, o_low))}",
        f"{fmt_abs(mean(ra, other) - mean(p_r0, other))} / {fmt_abs(mean(fa, other) - mean(p_f0, other))}",
        f"{fp(rel(p_r0, ra, other))} / {fp(rel(p_f0, fa, other))}",
    ])

# ---------------------------------------------------------------------------
# Quadrant entropy / base KL table (teacher trajectories)
# ---------------------------------------------------------------------------
ent_rows = []
for q in QUADS:
    m = qmask(t_hs, t_ht, q)
    ent_rows.append([
        q,
        f"{t_hs[m].mean():.3f}",
        f"{t_ht[m].mean():.3f}",
        f"{t_ht[m].mean() - t_hs[m].mean():+.3f}",
        f"{t_r0[m].mean():.3f}",
        f"{t_f0[m].mean():.3f}",
        f"{t_f0[m].mean() / t_r0[m].mean():.2f}",
    ])

# ---------------------------------------------------------------------------
# Build report
# ---------------------------------------------------------------------------
L = []
w = L.append


def add_table(header, rows):
    w(table(header, rows))
    w("")


w("# 2026-11-28 平衡 8 臂实验总结：RKL/FKL × 四象限")
w("")
w("生成时间：2026-11-29。数据：`outputs/bal_quad_20261128/`。")
w("")
w("## TL;DR")
w("")
w(
    "1. **teacher 轨迹上方向匹配成立，但每对 loss 都以另一方向为代价**："
    "HL-RKL 的 teacher RKL +14.4%、FKL −36.4%；LH-FKL 的 FKL +10.7%、RKL −11.0%；"
    "配错的 HL-FKL / LH-RKL 基本不迁移（FKL −2.9% / RKL −3.7%）。"
)
w(
    "2. **trade-off 是分布依赖的**：在学生自己的训练轨迹和 heldout 上，"
    "高 KL 位置几乎都双改善；只有 HL-RKL 的 FKL 仍为负"
    "（训练轨迹其他位置 −6.0%，heldout −9.5%）。teacher 轨迹把 trade-off 放大。"
)
w(
    "3. **non-target 效应 = 高 KL 方向性迁移 + 低 KL 普遍 collateral**。"
    "高 KL 非目标位置（r0>0.2）上，RKL 臂改善 RKL、伤 FKL，FKL 臂相反；"
    "低 KL bulk（r0≤0.2，1.54M 位置）上所有臂都小幅恶化两个 KL，是纯 collateral。"
)
w(
    "4. **几个“特别”的臂可以用梯度几何解释**：HL-FKL 在 HL 上 FKL 梯度退化成锐化，"
    "所以像 RKL 臂；HH-FKL / LL-FKL 在熵匹配的 HH/LL 上做平衡传输，"
    "所以 high-KL 非目标能双改善；RKL 臂始终 mode-seeking，仍会伤 FKL。"
)
w(
    "5. **本次 RKL/FKL 不是同一批位置**（每象限重叠 17–60%），"
    "跨 loss 比较受位置和 KL 大小混杂；下一步应跑 `bal_joint4_*` 同位置配对。"
)
w("")
w("---")
w("")
w("## 1. 设计与口径")
w("")
w("- 训练：HH/HL/LH/LL × {RKL, FKL} 共 8 臂；每象限 1,400 个位置；"
  "200 步、lr 3e-6、bs 64、seed 0；同一 base / teacher。")
w("- 训练数据：64 条固定轨迹，pool 共 86,803 个位置；"
  "heldout 为另外 64 条固定轨迹、122,159 个位置（与训练轨迹不重叠、同分布）。")
w("- teacher eval：Qwen3-4B-Instruct-2507 在 aime24/aime25/amc23 上自生成，"
  "100 题 × n=4 = 400 条轨迹，T=1，单条最长 16k token，共 2,204,546 个位置。")
w("- 指标：逐位置 full-vocab RKL = KL(p_S‖p_T)、FKL = KL(p_T‖p_S)；"
  "降幅为正表示比 base 更接近 teacher。")
w("- target 定义（teacher 报告口径）：full-vocab 熵象限 + base RKL>0.2。"
  "训练 mask 用的是 top-60 union 熵，这里只是近似。")
w("- non-target = target 之外的其余位置；"
  "`high-KL non-target` = 其他象限且 base RKL>0.2；"
  "`low-KL bulk` = base RKL≤0.2（所有臂的 target 之外，共 1,538,252 个位置）。")
w("")
w("### 1.1 位置重叠：RKL 与 FKL 不是同一批位置")
w("")
add_table(
    ["象限", "RKL n", "FKL n", "交集", "交集 / 每集", "Jaccard", "并集"],
    overlap_rows,
)
w("对应的 base KL：")
w("")
add_table(
    ["象限", "RKL 集 base RKL / FKL", "FKL 集 base RKL / FKL"],
    base_rows,
)
w("LH 最明显：RKL 集 base RKL/FKL ≈ 1.86/4.31，FKL 集 ≈ 0.90/1.74。"
  "所以本次跨 loss 的组间比较同时受“位置不同”和“KL 大小不同”影响。")
w("")
w("---")
w("")
w("## 2. teacher 轨迹：方向匹配与 trade-off")
w("")
w("### 2.1 整体（2,204,546 个位置）")
w("")
add_table(
    ["arm", "RKL base → arm", "ΔRKL", "FKL base → arm", "ΔFKL"],
    t_overall_rows,
)
w("读法：")
w("")
w("- **匹配对**：HL-RKL 的 RKL +14.4%、FKL −36.4%；LH-FKL 的 FKL +10.7%、RKL −11.0%。")
w("- **配错**：HL-FKL 的 FKL −2.9%、LH-RKL 的 RKL −3.7%，本方向收益明显变小甚至为负。")
w("- **HH/LL 较弱**：HH-RKL +6.2/−5.5；HH-FKL +0.2/+6.8；LL-RKL +6.2/−20.8；LL-FKL −3.5/+6.4。")
w("- 每一对 loss 都在“本方向改善、另一方向恶化”之间做 trade-off；"
  "RKL 臂普遍伤 FKL，FKL 臂伤 RKL 的程度整体小一些，但 LH-FKL 的 −11.0% 很显著。")
w("")
w("### 2.2 target vs non-target")
w("")
add_table(
    ["arm", "target n", "target ΔRKL / ΔFKL", "non-target ΔRKL / ΔFKL"],
    t_tn_rows,
)
w("匹配 loss 的收益集中在目标区域；反向代价主要来自 non-target。"
  "例如 HL-RKL 的 FKL 在 target 是 −12.1%，non-target 是 −42.8%；"
  "LH-FKL 的 RKL 在 target 是 +12.3%，non-target 是 −12.1%。")
w("")
w("### 2.3 heldout（同分布固定轨迹，122,159 个位置）")
w("")
add_table(["arm", "heldout ΔRKL", "heldout ΔFKL"], h_overall_rows)
w("heldout 上 8 臂几乎都是双降；唯一负的是 HL-RKL 的 FKL（−9.5%）。"
  "这与 teacher 轨迹上的强 trade-off 形成鲜明对比。")
w("")
w("---")
w("")
w("## 3. teacher non-target：高 KL 迁移 vs 低 KL collateral")
w("")
add_table(
    ["arm", "high-KL n", "high-KL ΔRKL / ΔFKL", "low-KL ΔRKL / ΔFKL",
     "net ΔRKL / ΔFKL", "net RKL% / FKL%"],
    t_dec_rows,
)
w("口径：Δ = arm − base，负 = 更接近教师；high-KL 为其他象限且 base RKL>0.2；"
  "low-KL 为 base RKL≤0.2（所有臂的 target 之外）。")
w("")
w("读法：")
w("")
w("- **低 KL bulk 是 universal collateral**：8 臂全部小幅恶化两个 KL"
  "（RKL +0.001～+0.057，FKL +0.008～+0.020）。这块占 teacher 位置的大多数，纯 collateral。")
w("- **高 KL 非目标才体现 loss 方向**：RKL 臂改善 RKL、伤 FKL；FKL 臂改善 FKL、伤 RKL。"
  "HL-RKL 的 FKL +0.408、LL-RKL 的 FKL +0.229 是最大的高 KL 反向代价。")
w("- **net 符号可能被低 KL 体量翻转**：LH-RKL 的高 KL 非目标其实两个方向都略微改善"
  "（−0.039/−0.005），但低 KL collateral（+0.044/+0.014）把 net 拉成双负；"
  "LL-FKL 的高 KL 非目标双改善（−0.083/−0.093），但 LL 残差的低 KL collateral 把 net RKL 翻负。")
w("")
w("### 3.1 高 KL 非目标按象限拆（相对降幅，正=改善）")
w("")
add_table(
    ["arm (target)", "HH", "HL", "LH", "LL"],
    t_matrix_rows,
)
w("每格为 RKL / FKL；— 为该臂自己的 target 象限。"
  "LL 列是 LL 象限中 base RKL>0.2 的位置；LL 的 base KL 组成与 HH/HL/LH 不同，"
  "百分比需结合绝对量看。")
w("")
w("---")
w("")
w("## 4. 训练轨迹的其他位置：on-policy 上几乎都双改善")
w("")
w("每个 arm 看自己 1,400 个 selected 之外的 85,403 个位置。"
  "selected 上所有臂都大幅双降（RKL −0.8～−2.8，FKL −0.9～−4.0），这里只看 other。")
w("")
add_table(
    ["arm", "selected RKL% / FKL%", "other high-KL ΔRKL / ΔFKL",
     "other low-KL ΔRKL / ΔFKL", "other net ΔRKL / ΔFKL", "other net RKL% / FKL%"],
    p_sel_rows,
)
w("读法：")
w("")
w("- **高 KL other：8 臂几乎都双改善**；唯一例外是 HL-RKL 的 FKL +0.028（基本持平）。"
  "HL-FKL 在这里是 −0.546/−0.677，不再像 teacher 上的 RKL 臂；HH-FKL / LL-FKL 也都双改善。")
w("- **低 KL other：所有臂都小幅恶化**（RKL +0.001～+0.048，FKL +0.001～+0.024），"
  "和 teacher 上一样是 universal collateral；但高 KL 的改善更大，net 仍为正。")
w("- **net：8 臂里只有 HL-RKL 的 FKL 是负的（−6.0%）**，其余都双正"
  "（RKL +25～34%，FKL +17～54%）。")
w("")
w("这说明 RKL→FKL 和 FKL→RKL 的代价不对称：HL-RKL 的 FKL 代价在 on-policy 上也存在"
  "（RKL 锐化会压 excess mass）；FKL 臂的 RKL 代价在 on-policy 上基本消失，"
  "主要在 teacher 轨迹上出现（铺开的质量容易落到 teacher 的低概率区）。")
w("")
w("---")
w("")
w("## 5. 机制：熵差决定 FKL 更新是锐化、铺开还是平衡传输")
w("")
add_table(
    ["象限", "H_S", "H_T", "H_T−H_S", "base RKL", "base FKL", "FKL/RKL"],
    ent_rows,
)
w("FKL 对 logits 的梯度是逐 token 的 `q−t`；RKL 的梯度是 mode-seeking"
  "（`q (log(q/t) − RKL)`）。")
w("")
w("- **HL**：学生宽、教师尖（gap −0.87）。FKL 梯度在 teacher top 上抬、尾部压，"
  "净效果是锐化——和 RKL 同方向。")
w("- **LH**：学生窄、教师宽（gap +0.63）。FKL 梯度把质量铺到 teacher 的支撑上，净效果是铺开。")
w("- **HH/LL**：熵匹配（gap −0.24 / −0.05）。FKL 梯度没有系统性锐化/铺开，"
  "更像“把质量从 q 多的地方搬到 t 多的地方”的平衡传输。")
w("")
w("### 5.1 为什么 HL-FKL 像 RKL 臂")
w("")
w("- HL 上 q 宽、t 尖，FKL 梯度是锐化；而且 teacher HL 的 base FKL 只有 0.97，"
  "FKL 可改善空间小。HL-FKL 在 target 上 RKL +13.2%、FKL 只有 +1.7%，"
  "high-KL 非目标 RKL 全面改善（HH −0.104 / LH −0.116 / LL −0.106），"
  "FKL 只在 teacher 更宽的 LH 改善（−0.191），在 teacher 更尖的 LL 反而 +0.050。")
w("- 表面是 FKL 臂，实际更新方向更像 RKL：削掉学生多余的尾部质量。")
w("")
w("### 5.2 为什么 HH-FKL / LL-FKL 在 high-KL 非目标上双改善")
w("")
w("- HH 和 LL 是熵匹配的，训练学到的 FKL 更新方向性弱，是平衡传输；"
  "到 non-target 上，只要还是朝 teacher 搬质量，就能同时降低 RKL 和 FKL。")
w("- 证据（high-KL 非目标，其他三个象限全部双改善）：")
w("  - HH-FKL：HL −0.161/−0.032，LH −0.143/−0.507，LL −0.006/−0.058。")
w("  - LL-FKL：HH −0.048/−0.069，HL −0.109/−0.012，LH −0.132/−0.507。")
w("- 对比 HL/LH：熵差大，训练学到的是强锐化/强铺开；"
  "non-target 上必然一边改善、一边恶化。HL-RKL 和 LH-FKL 就是强方向性。")
w("")
w("### 5.3 为什么 RKL 臂没有这种双改善")
w("")
w("RKL 梯度本身是 mode-seeking：它总是压低 q 相对 t 的 excess mass，"
  "即使 q 和 t 熵匹配也会锐化。所以 HH-RKL / LL-RKL 在 high-KL 非目标上仍然伤 FKL"
  "（+0.027 / +0.229）。HH-FKL / LL-FKL 的双改善是 FKL 在熵匹配区域的特性，"
  "不是所有 loss 都有。")
w("")
w("---")
w("")
w("## 6. 结论")
w("")
w("1. **方向匹配成立，但有代价**：HL-RKL 和 LH-FKL 分别在 RKL/FKL 上迁移最好；"
  "配错的 HL-FKL / LH-RKL 本方向收益明显变小。每个匹配 loss 都用另一方向的 KL 作为代价。")
w("2. **trade-off 是 off-distribution 现象**：训练轨迹 other 和 heldout 上几乎都双改善，"
  "只有 HL-RKL 的 FKL 仍为负；teacher 轨迹把 trade-off 放大。")
w("3. **non-target 是两层结构**：高 KL 非目标体现 loss 方向；低 KL bulk 是普遍 collateral。"
  "net 符号经常被低 KL 体量决定，不能只看总均值。")
w("4. **特殊臂的机制**：HL-FKL 在 HL 的 FKL 梯度退化为锐化；HH-FKL / LL-FKL 在熵匹配区域"
  "做平衡传输；RKL 臂始终 mode-seeking。")
w("5. **LL 位置基数低**：LL 的 base KL 很小（RKL 0.24 / FKL 0.15），"
  "相对百分比容易放大；分析时应看绝对变化和分层。")
w("")
w("---")
w("")
w("## 7. 注意与下一步")
w("")
w("### 7.1 本次结果的限制")
w("")
w("- **RKL/FKL 不是同位置配对**：每象限重叠 17.3–60.1%（LH 39.7%），"
  "且两套位置的 base KL 差异很大（LH 的 RKL 集总 KL≈6.18，FKL 集≈2.64）。"
  "跨 loss 的组间比较受位置和 KL 大小混杂，不能做 per-position 归因。")
w("- **target 是近似**：teacher/holdout 报告用 full-vocab 熵，训练 mask 用 top-60 union 熵；"
  "边界附近的结论要留余地。")
w("- **没有存每臂熵**：eval 只存了 KL 和 base 的 H_S/H_T；"
  "“HL-FKL 像 RKL”“双改善”等机制解释来自梯度和 KL 模式，不是直接测量的 arm 熵。")
w("- **teacher 轨迹是 off-distribution**：不同模型、不同 prompt、不同长度；"
  "teacher KL 不是 benchmark accuracy，只说明“在教师状态上更接近教师”。")
w("- 每臂只训练 1,400 个位置、200 步；训练集拟合（selected 降幅 75–99%）远大于迁移"
  "（teacher 本方向增益约 6–14%，反向代价另计）。")
w("")
w("### 7.2 下一步：joint4 paired")
w("")
w("- 跑 `bal_joint4_*`：每象限 760 个位置，RKL/FKL 共用同一批位置；先做 HL/LH × {RKL,FKL} 四臂。")
w("- 分析重点：同位置 per-position 配对差（RKL − FKL），按 base KL 分位/象限分层，"
  "再叠加 ANCOVA（协变量 base RKL、FKL 或 total）。")
w("- eval 时建议额外保存每臂 `hs_<arm>`、top1 概率，最好再存 teacher top-k，"
  "这样可以直接验证熵变化和梯度几何解释。")
w("- 主判据继续用 teacher eval；heldout 只作为同分布泛化的辅助。")
w("")
w("---")
w("")
w("## 8. 产物")
w("")
w("- 总体：`outputs/bal_quad_20261128/eval/teacher_eval_summary.md`、"
  "`eval/holdout_summary.md`、`heldout_stratified/SUMMARY_zh.md`。")
w("- 逐臂 teacher 局部：`outputs/bal_quad_20261128/teacher_quadrant/<arm>/REPORT_zh.md`。")
w("- 逐臂 heldout 分层：`outputs/bal_quad_20261128/heldout_stratified/<ARM>/REPORT_zh.md`。")
w("- 原始逐位置数组：`eval/teacher_position_kl.npz`、`eval/holdout_position_kl.npz`、"
  "`eval/pool_position_kl.npz`；位置 flag：`tasks/balanced_quadrants_20261128/positions.npz`。")
w("- LH-FKL 非目标结论翻转的逐位置归因：`outputs/bal_quad_20261128/analysis_lh_fkl/REPORT_zh.md`。")
w("- 本报告生成脚本：`scripts/analysis/make_bal_quad_report.py`；"
  "重新生成：`python -I scripts/analysis/make_bal_quad_report.py`。")
w("")

OUT.write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUT} ({len(L)} lines)")
