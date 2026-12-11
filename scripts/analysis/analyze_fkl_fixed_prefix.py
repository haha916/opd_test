#!/usr/bin/env python
"""Fixed-prefix comparison of the four FKL arms.

All four arms (HH-FKL, HL-FKL, LH-FKL, LL-FKL) are scored on the SAME
evaluation positions.  The evaluation cells are defined only by base
quantities (base RKL bin, base top-1 agreement, base entropy quadrant),
so changing the training arm does not change which positions are compared.

Outputs:
  outputs/bal_quad_20261128/analysis_lh_fkl/FKL_fixed_prefix_zh.md
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_fkl_fixed_teacher_heatmap.png
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_fkl_fixed_heldout_heatmap.png
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_fkl_key_cells.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/bal_quad_20261128"
OUTDIR = ROOT / "analysis_lh_fkl"
OUTDIR.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("HH-FKL", "hh_fkl"),
    ("HL-FKL", "hl_fkl"),
    ("LH-FKL", "lh_fkl"),
    ("LL-FKL", "ll_fkl"),
]
BINS = [(0.0, 0.2), (0.2, 0.54), (0.54, 1.40), (1.40, 4.0), (4.0, np.inf)]
BIN_NAMES = ["0–0.2", "0.2–0.54", "0.54–1.40", "1.40–4", ">4"]
CELLS = [(bi, mv) for bi in range(len(BINS)) for mv in (True, False)]


def load(npz):
    z = np.load(REPO / npz)
    hs = z["hs_base"].astype(np.float64)
    ht = z["ht_base"].astype(np.float64)
    r0 = z["rkl_base"].astype(np.float64)
    f0 = z["fkl_base"].astype(np.float64)
    tm = z["top1match_base"].astype(bool)
    # Common evaluation mask, defined only by base: outside the LH target region.
    # This is the same prefix set used in the LH-FKL flip analysis, applied to all arms.
    mask = ~((hs < 1) & (ht >= 1) & (r0 > 0.2))
    return z, hs, ht, r0, f0, tm, mask


def cell_mask(r0, tm, bi, mv):
    lo, hi = BINS[bi]
    return (r0 >= lo) & (r0 < hi) & (tm == mv)


def deltas(z, key, r0, f0):
    return (z[f"rkl_{key}"].astype(np.float64) - r0,
            z[f"fkl_{key}"].astype(np.float64) - f0)


def cell_table(z, r0, f0, tm, mask):
    out = {}
    for label, key in ARMS:
        dr, df = deltas(z, key, r0, f0)
        for bi, mv in CELLS:
            m = mask & cell_mask(r0, tm, bi, mv)
            out[(label, bi, mv)] = (float(dr[m].mean()), float(df[m].mean()), int(m.sum()))
    return out


Tz, Ths, Tht, Tr0, Tf0, Ttm, Tmask = load("outputs/bal_quad_20261128/eval/teacher_position_kl.npz")
Hz, Hhs, Hht, Hr0, Hf0, Htm, Hmask = load("outputs/bal_quad_20261128/eval/holdout_position_kl.npz")

TC = cell_table(Tz, Tr0, Tf0, Ttm, Tmask)
HC = cell_table(Hz, Hr0, Hf0, Htm, Hmask)


def pf(x):
    return f"{x:+.3f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def fig_heatmap(cells, title, path):
    # same column order as the report table: all match bins, then all mismatch bins
    fig_cells = ([(bi, True) for bi in range(len(BINS))]
                 + [(bi, False) for bi in range(len(BINS))])
    mat = np.zeros((len(ARMS), len(fig_cells)))
    for i, (label, key) in enumerate(ARMS):
        for j, (bi, mv) in enumerate(fig_cells):
            mat[i, j] = cells[(label, bi, mv)][0]
    vmax = max(0.5, float(np.max(np.abs(mat))))
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    ax.set_yticks(range(len(ARMS)), [a[0] for a in ARMS])
    xt = [f"M\n{BIN_NAMES[bi]}" if mv else f"X\n{BIN_NAMES[bi]}"
          for bi, mv in fig_cells]
    ax.set_xticks(range(len(fig_cells)), xt, fontsize=8)
    ax.set_title(title)
    for i in range(len(ARMS)):
        for j in range(len(fig_cells)):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center",
                    fontsize=7.5)
    # highlight 1.40-4 match (third match column, index 3)
    ax.add_patch(Rectangle((2.5, -0.5), 1, len(ARMS), fill=False,
                           edgecolor="black", lw=2))
    fig.colorbar(im, ax=ax, shrink=0.8, label="ΔRKL (arm − base)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


fig_heatmap(TC, "teacher trajectories: ΔRKL by FKL arm × base-defined cell",
            OUTDIR / "fig_fkl_fixed_teacher_heatmap.png")
fig_heatmap(HC, "held-out trajectories: ΔRKL by FKL arm × base-defined cell",
            OUTDIR / "fig_fkl_fixed_heldout_heatmap.png")


def key_cell_table(bi, mv):
    rows = []
    for label, key in ARMS:
        tr, tf, tn = TC[(label, bi, mv)]
        hr, hf, hn = HC[(label, bi, mv)]
        flip = "**yes**" if (tr > 0 and hr < 0) else "no"
        rows.append([label, f"{tr:+.3f}", f"{tf:+.3f}",
                     f"{hr:+.3f}", f"{hf:+.3f}", f"{tr - hr:+.3f}", flip])
    return rows


def fig_key_cells():
    panels = [(3, True, "1.40–4, top-1 match"),
              (2, True, "0.54–1.40, top-1 match")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x = np.arange(len(ARMS))
    for ax, (bi, mv, title) in zip(axes, panels):
        tvals = [TC[(a[0], bi, mv)][0] for a in ARMS]
        hvals = [HC[(a[0], bi, mv)][0] for a in ARMS]
        w = 0.38
        b1 = ax.bar(x - w / 2, tvals, w, label="teacher", color="tab:red")
        b2 = ax.bar(x + w / 2, hvals, w, label="held-out", color="tab:blue")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [a[0] for a in ARMS], fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("ΔRKL (arm − base)")
        ax.legend(fontsize=8)
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.02),
                        f"{v:+.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTDIR / "fig_fkl_key_cells.png", bbox_inches="tight")
    plt.close(fig)


fig_key_cells()

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
L = []
w = L.append


def add_table(header, rows):
    w(table(header, rows))
    w("")


w("# FKL 四臂：固定评估前缀的迁移方向")
w("")
w("生成时间：2026-11-29。数据：`outputs/bal_quad_20261128/eval/*position_kl.npz`。")
w("")
w("**设计**：固定 loss 为 FKL，4 个训练臂（HH/HL/LH/LL-FKL）都在**完全相同的评估位置**上打分。"
  "评估前缀集取 LH target 之外的共同集合（`~(H_S<1 & H_T>=1 & base RKL>0.2)`，只由 base 定义），"
  "对四个臂完全相同；评估分组也只由 base 定义：base RKL bin × base top-1 一致/不一致。"
  "每个 arm 的 Δ 都是同一个 (traj,pos) 上的 arm−base。"
  "本次比较不再使用“每个 arm 自己的 non-target”，因为那会同时换掉被评估的位置。")
w("")
w("## 一眼结论")
w("")
w("**1.40–4、top-1 一致的格子：只有 LH-FKL 出现符号翻转。**")
w("")
add_table(
    ["arm", "teacher ΔRKL", "teacher ΔFKL", "held-out ΔRKL", "held-out ΔFKL",
     "teacher−held-out ΔRKL", "sign flip?"],
    key_cell_table(3, True),
)
w("")
w("- HH-FKL、HL-FKL、LL-FKL 在 teacher 和 heldout 上都是负的（更接近 teacher），只是 heldout 更负；"
  "没有 teacher 正 / heldout 负的翻转。")
w("- **LH-FKL 是唯一在 teacher 上为正（+0.202）、在 heldout 上为负（−0.512）的 FKL 臂。**"
  "这就是你问的 −0.512 对 +0.202 翻转；它没有在另外三个 FKL 臂上出现。")
w("- 四个臂的 teacher−heldout 差都在 +0.67～+0.75 左右，幅度接近；"
  "差别在于 teacher 侧的绝对方向：LH-FKL 是唯一变差的。")
w("")
w("对照：**0.54–1.40、top-1 一致的格子**，teacher 四个臂都为正（+0.008～+0.363）；"
  "heldout 上 HH/HL/LL 为负，LH 只有 +0.012（几乎不翻）。"
  "所以这里 HH/HL/LL 出现翻转，LH 是大幅衰减但不翻；不是四臂共有的符号翻转。"
  "1.40–4 才是 LH 特有的符号翻转。")
w("")
add_table(
    ["arm", "teacher ΔRKL", "teacher ΔFKL", "held-out ΔRKL", "held-out ΔFKL",
     "teacher−held-out ΔRKL", "sign flip?"],
    key_cell_table(2, True),
)
w("")
w("对照：**1.40–4、top-1 不一致**，四个臂都是 teacher 负、heldout 负，"
  "heldout 改善更多，但没有符号翻转。")
w("")
add_table(
    ["arm", "teacher ΔRKL", "teacher ΔFKL", "held-out ΔRKL", "held-out ΔFKL",
     "teacher−held-out ΔRKL", "sign flip?"],
    key_cell_table(3, False),
)
w("")
w("---")
w("")
w("## 1. teacher 轨迹：4 臂 × 10 个 base-defined 格子")
w("")
w("![teacher heatmap](fig_fkl_fixed_teacher_heatmap.png)")
w("")
w("列 `M` = base top-1 一致，`X` = 不一致；每格 `ΔRKL / ΔFKL`，负 = 更接近 teacher。")
w("")
rows = []
for label, key in ARMS:
    row = [label]
    for bi in range(len(BINS)):
        tr, tf, tn = TC[(label, bi, True)]
        row.append(f"{tr:+.3f}/{tf:+.3f}")
    for bi in range(len(BINS)):
        tr, tf, tn = TC[(label, bi, False)]
        row.append(f"{tr:+.3f}/{tf:+.3f}")
    rows.append(row)
add_table(
    ["arm", "M:0–0.2", "M:0.2–0.54", "M:0.54–1.40", "M:1.40–4", "M:>4",
     "X:0–0.2", "X:0.2–0.54", "X:0.54–1.40", "X:1.40–4", "X:>4"],
    rows,
)
w("## 2. held-out 轨迹：同样的 4 臂 × 10 格")
w("")
w("![heldout heatmap](fig_fkl_fixed_heldout_heatmap.png)")
w("")
rows = []
for label, key in ARMS:
    row = [label]
    for bi in range(len(BINS)):
        tr, tf, tn = HC[(label, bi, True)]
        row.append(f"{tr:+.3f}/{tf:+.3f}")
    for bi in range(len(BINS)):
        tr, tf, tn = HC[(label, bi, False)]
        row.append(f"{tr:+.3f}/{tf:+.3f}")
    rows.append(row)
add_table(
    ["arm", "M:0–0.2", "M:0.2–0.54", "M:0.54–1.40", "M:1.40–4", "M:>4",
     "X:0–0.2", "X:0.2–0.54", "X:0.54–1.40", "X:1.40–4", "X:>4"],
    rows,
)
w("![key cells](fig_fkl_key_cells.png)")
w("")
w("## 3. 补充：按 base 熵象限")
w("")
w("同样的固定前缀口径，按 base 的 full-vocab 熵象限 HH/HL/LH/LL 分组（每格 ΔRKL / ΔFKL）。")
w("")
quads = {
    "HH": (Ths >= 1) & (Tht >= 1),
    "HL": (Ths >= 1) & (Tht < 1),
    "LH": (Ths < 1) & (Tht >= 1),
    "LL": (Ths < 1) & (Tht < 1),
}
hquads = {
    "HH": (Hhs >= 1) & (Hht >= 1),
    "HL": (Hhs >= 1) & (Hht < 1),
    "LH": (Hhs < 1) & (Hht >= 1),
    "LL": (Hhs < 1) & (Hht < 1),
}
rows = []
for label, key in ARMS:
    row = [label]
    drT, dfT = deltas(Tz, key, Tr0, Tf0)
    drH, dfH = deltas(Hz, key, Hr0, Hf0)
    for q in ["HH", "HL", "LH", "LL"]:
        m = Tmask & quads[q]
        row.append(f"{drT[m].mean():+.3f}/{dfT[m].mean():+.3f}")
    for q in ["HH", "HL", "LH", "LL"]:
        m = Hmask & hquads[q]
        row.append(f"{drH[m].mean():+.3f}/{dfH[m].mean():+.3f}")
    rows.append(row)
add_table(
    ["arm", "T:HH", "T:HL", "T:LH", "T:LL", "H:HH", "H:HL", "H:LH", "H:LL"],
    rows,
)
w("象限表里四臂的差别没有 1.40–4 match 那么尖锐：teacher 上 HH/HL 是改善，"
  "LH 的残留（非 target）反而略正（约 +0.10），LL 接近 0 或略正；"
  "heldout 上四个象限都改善。四臂在象限层面的差别不大，"
  "说明 1.40–4 match 的 LH 特异性是更细的位置类型，而不是整个熵象限。")
w("")
w("## 4. 怎么读")
w("")
w("1. **同一批前缀的固定比较是必要的**：原来的 non-target 随 arm 变，"
  "跨臂比较会同时换位置；这里所有 arm 用同一个 base-defined mask。")
w("2. **1.40–4 match 是 LH 选点特有的**：只有 LH-FKL 在 teacher 上为正、heldout 上为负；"
  "HH/HL/LL-FKL 都是两边负。这直接支持“只改固定轨迹上的监督位置，就能改变同一组未训练前缀的迁移方向”。")
w("3. **0.54–1.40 match：HH/HL/LL 翻转，LH 不翻**：teacher 四臂都正；"
  "heldout HH/HL/LL 为负，LH 只有 +0.012。"
  "LH 的 teacher 侧最大、heldout 侧也最高，所以这里 LH 不是“共有的翻转”，而是大幅衰减但不翻。")
w("4. **1.40–4 mismatch 四臂都是两边负**，heldout 改善更多；"
  "这里没有符号翻转，说明 mismatch 的 heldout 优势是四臂共有的。")
w("5. 下一步的概率分解应优先做 **1.40–4 match**（LH 特异性最强）和 **0.54–1.40 match**"
  "（HH/HL/LL 翻转、LH 不翻，用来对比）。")
w("")
w("## 5. 产物")
w("")
w("- 图：`fig_fkl_fixed_teacher_heatmap.png`、`fig_fkl_fixed_heldout_heatmap.png`、"
  "`fig_fkl_key_cells.png`。")
w("- 本报告：`FKL_fixed_prefix_zh.md`。")
w("- 脚本：`scripts/analysis/analyze_fkl_fixed_prefix.py`；"
  "重跑：`python -I scripts/analysis/analyze_fkl_fixed_prefix.py`。")
w("")

(OUTDIR / "FKL_fixed_prefix_zh.md").write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUTDIR / 'FKL_fixed_prefix_zh.md'} ({len(L)} lines)")
