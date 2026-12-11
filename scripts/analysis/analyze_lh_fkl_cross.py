#!/usr/bin/env python
"""Cross high base-RKL bins with top-1 agreement for LH-FKL.

This answers the first priority: a high-KL x top-1-match cross table, plus a
Kitagawa decomposition of the teacher-vs-heldout gap into composition and
within-cell components.

Outputs:
  outputs/bal_quad_20261128/analysis_lh_fkl/CROSS_top1_kl_zh.md
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_cross_heatmap.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/bal_quad_20261128"
OUTDIR = ROOT / "analysis_lh_fkl"
OUTDIR.mkdir(parents=True, exist_ok=True)

ARM = "lh_fkl"
BINS = [(0.0, 0.2), (0.2, 0.54), (0.54, 1.40), (1.40, 4.0), (4.0, np.inf)]
BIN_NAMES = ["0–0.2", "0.2–0.54", "0.54–1.40", "1.40–4", ">4"]


def load(npz):
    z = np.load(REPO / npz)
    hs = z["hs_base"].astype(np.float64)
    ht = z["ht_base"].astype(np.float64)
    r0 = z["rkl_base"].astype(np.float64)
    f0 = z["fkl_base"].astype(np.float64)
    ra = z[f"rkl_{ARM}"].astype(np.float64)
    fa = z[f"fkl_{ARM}"].astype(np.float64)
    tm = z["top1match_base"].astype(bool)
    ps1 = z["ps1_base"].astype(np.float64)
    pt1 = z["pt1_base"].astype(np.float64)
    pst = (z["ps_at_t1_base"].astype(np.float64)
           if "ps_at_t1_base" in z.files else np.full_like(ps1, np.nan))
    pts = (z["pt_at_s1_base"].astype(np.float64)
           if "pt_at_s1_base" in z.files else np.full_like(ps1, np.nan))
    m = ~((hs < 1) & (ht >= 1) & (r0 > 0.2))
    return dict(
        r0=r0[m], f0=f0[m], ra=ra[m], fa=fa[m], tm=tm[m],
        ps1=ps1[m], pt1=pt1[m], pst=pst[m], pts=pts[m],
    )


T = load("outputs/bal_quad_20261128/eval/teacher_position_kl.npz")
H = load("outputs/bal_quad_20261128/eval/holdout_position_kl.npz")


def cell_stats(d):
    dr = d["ra"] - d["r0"]
    df = d["fa"] - d["f0"]
    out = {}
    for bi, (lo, hi) in enumerate(BINS):
        for mv in (True, False):
            m = (d["r0"] >= lo) & (d["r0"] < hi) & (d["tm"] == mv)
            out[(bi, mv)] = dict(
                n=int(m.sum()), frac=float(m.mean()),
                mr=float(dr[m].mean()) if m.any() else float("nan"),
                mf=float(df[m].mean()) if m.any() else float("nan"),
                both=float(((dr[m] < 0) & (df[m] < 0)).mean()) if m.any() else float("nan"),
            )
    return out


cT = cell_stats(T)
cH = cell_stats(H)


def pf(x):
    return f"{x*100:.1f}%"


def ff(x):
    return f"{x:+.4f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Kitagawa decomposition
# ---------------------------------------------------------------------------
def kitagawa(a, b):
    gap = a["frac"] * a["mr"] - b["frac"] * b["mr"]
    comp = (a["frac"] - b["frac"]) * (a["mr"] + b["mr"]) / 2.0
    within = (a["frac"] + b["frac"]) / 2.0 * (a["mr"] - b["mr"])
    return gap, comp, within


cells = []
for bi in range(len(BINS)):
    for mv in (True, False):
        a, b = cT[(bi, mv)], cH[(bi, mv)]
        gap, comp, within = kitagawa(a, b)
        cells.append(dict(bi=bi, mv=mv, a=a, b=b, gap=gap, comp=comp, within=within))

tot_gap = sum(c["gap"] for c in cells)
tot_comp = sum(c["comp"] for c in cells)
tot_within = sum(c["within"] for c in cells)

# ---------------------------------------------------------------------------
# Base-side binary/conditional preview (where available)
# ---------------------------------------------------------------------------
def binary_rkl(p, t):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    t = np.clip(t, 1e-12, 1 - 1e-12)
    return p * np.log(p / t) + (1 - p) * np.log((1 - p) / (1 - t))


base_rows = []
for label, d in [("teacher", T), ("held-out", H)]:
    for bi, (lo, hi) in enumerate(BINS):
        for mv in (True, False):
            m = (d["r0"] >= lo) & (d["r0"] < hi) & (d["tm"] == mv)
            if not m.any():
                continue
            if mv:
                pa = d["ps1"][m]
                tag = "match"
            else:
                if np.isnan(d["pst"][m]).all():
                    base_rows.append([label, BIN_NAMES[bi], "mismatch",
                                      f"{int(m.sum()):,}", "—", "—", "—", "—"])
                    continue
                pa = d["pst"][m]
                tag = "mismatch"
            ta = d["pt1"][m]
            b = binary_rkl(pa, ta)
            cond = d["r0"][m] - b
            base_rows.append([
                label, BIN_NAMES[bi], tag, f"{int(m.sum()):,}",
                f"{pa.mean():.3f}", f"{ta.mean():.3f}",
                f"{d['r0'][m].mean():.3f}",
                f"{b.mean():+.3f} / {cond.mean():+.3f}",
            ])

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_heatmap():
    # rows: 5 KL bins; cols: match, mismatch
    mat_T = np.full((len(BINS), 2), np.nan)
    mat_H = np.full((len(BINS), 2), np.nan)
    mat_G = np.full((len(BINS), 2), np.nan)
    for c in cells:
        j = 0 if c["mv"] else 1
        mat_T[c["bi"], j] = c["a"]["mr"]
        mat_H[c["bi"], j] = c["b"]["mr"]
        mat_G[c["bi"], j] = c["gap"]

    vmax = max(np.nanmax(np.abs(mat_T)), np.nanmax(np.abs(mat_H)), 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                             constrained_layout=True)
    for ax, mat, title, cmap, norm in [
        (axes[0], mat_T, "teacher mean ΔRKL", "RdBu_r", TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)),
        (axes[1], mat_H, "held-out mean ΔRKL", "RdBu_r", TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)),
        (axes[2], mat_G, "gap contribution (T−H)", "RdBu_r",
         TwoSlopeNorm(vmin=-max(0.03, np.nanmax(np.abs(mat_G))), vcenter=0,
                      vmax=max(0.03, np.nanmax(np.abs(mat_G))))),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks([0, 1], ["top-1 match", "top-1 mismatch"])
        ax.set_yticks(range(len(BINS)), BIN_NAMES)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        ax.set_title(title)
        for i in range(len(BINS)):
            for j in range(2):
                v = mat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("LH-FKL: base-RKL × top-1 agreement (all non-target)", fontsize=10, y=1.02)
    fig.savefig(OUTDIR / "fig_cross_heatmap.png", bbox_inches="tight")
    plt.close(fig)


fig_heatmap()

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
L = []
w = L.append


def add_table(header, rows):
    w(table(header, rows))
    w("")


w("# LH-FKL：高 base-RKL × top-1 一致性交叉表")
w("")
w("生成时间：2026-11-29。数据：`outputs/bal_quad_20261128/eval/*position_kl.npz`。")
w("")
w("## TL;DR")
w("")
w(
    f"1. teacher−heldout 的 ΔRKL 总差距是 **{tot_gap:+.4f}**。"
    f"Kitagawa 分解：**组内差异 {tot_within:+.4f}**，"
    f"**组成差异 {tot_comp:+.4f}**。组成项是负的，说明两套轨迹的 KL×top-1 占比"
    "不但不解释差距，反而略微抵消；差距几乎全部来自同一格内部的幅度差异。"
)
w(
    "2. 最大的几格（gap contribution）："
    "1.40–4 mismatch（+0.0285）、0.54–1.40 match（+0.0215）、"
    ">4 mismatch（+0.0207）、0.2–0.54 match（+0.0170）、"
    "1.40–4 match（+0.0113）、0.54–1.40 mismatch（+0.0097）。"
    "match 的边际贡献 0.0551、mismatch 0.0601，和之前一致，但交叉表说明"
    "mismatch 的贡献主要来自 1.40–4 和 >4，而不是 0.54–1.40。"
)
w(
    "3. 你点名的 0.54–1.40 区间确实有符号翻转：teacher +0.230，heldout −0.121。"
    "拆开看：**match** teacher +0.363 / heldout +0.0115；"
    "**mismatch** teacher +0.038 / heldout −0.233。"
    "teacher 的正均值由 match 子集驱动（match 占该 bin 的 59.0%）；"
    "heldout 的负均值由 mismatch 子集驱动（mismatch 占 54.2%）。"
    "该 bin 的 gap 也是组内项（+0.0158）大于组成项（+0.0057）。"
)
w(
    "4. 高 KL + top-1 一致时，teacher 的额外损失主要在 0.54–1.40 match "
    "（+0.0215 gap）和 0.2–0.54 match（+0.0170 gap）；"
    "高 KL + top-1 不一致时，heldout 的优势主要在 1.40–4 mismatch "
    "（+0.0285 gap）和 >4 mismatch（+0.0207 gap）。"
)
w("")
w("---")
w("")
w("## 1. 口径")
w("")
w("- arm：LH-FKL；non-target = 不在 LH target（`H_S<1 & H_T>=1 & base RKL>0.2`）的位置。")
w("- base RKL bins：0–0.2、0.2–0.54、0.54–1.40、1.40–4、>4。"
  "0.54–1.40 是你报告里提到出现符号翻转的那一段。")
w("- top-1 一致性：`top1match_base`，即 base 学生与教师在 base 分布下的 argmax 是否相同。")
w("- Δ = arm − base；负 = 更接近 teacher。")
w("- teacher n=2,165,963；heldout n=117,838。")
w("")
w("## 2. 交叉表")
w("")
w("![heatmap](fig_cross_heatmap.png)")
w("")
w("每格：n / 占该数据集比例 / mean ΔRKL / mean ΔFKL / both-improve 比例。")
w("")
rows = []
for bi in range(len(BINS)):
    for mv in (True, False):
        a = cT[(bi, mv)]
        b = cH[(bi, mv)]
        tag = "match" if mv else "mismatch"
        rows.append([
            BIN_NAMES[bi], tag,
            f"{a['n']:,} / {pf(a['frac'])} / {ff(a['mr'])} / {ff(a['mf'])} / {pf(a['both'])}",
            f"{b['n']:,} / {pf(b['frac'])} / {ff(b['mr'])} / {ff(b['mf'])} / {pf(b['both'])}",
        ])
add_table(
    ["base RKL bin", "top-1", "teacher n / frac / ΔRKL / ΔFKL / both",
     "held-out n / frac / ΔRKL / ΔFKL / both"],
    rows,
)
w("## 3. 差距分解（Kitagawa）")
w("")
w("每格的 gap contribution = `f_T·m_T − f_H·m_H`；"
  "composition = `(f_T−f_H)·(m_T+m_H)/2`；within = `(f_T+f_H)/2·(m_T−m_H)`。"
  "三者满足 gap = composition + within。")
w("")
rows = []
for c in cells:
    rows.append([
        BIN_NAMES[c["bi"]], "match" if c["mv"] else "mismatch",
        ff(c["gap"]), ff(c["comp"]), ff(c["within"]),
    ])
rows.append(["total", "—", ff(tot_gap), ff(tot_comp), ff(tot_within)])
add_table(
    ["base RKL bin", "top-1", "gap contribution", "composition", "within"],
    rows,
)
w(f"总差距 {tot_gap:+.4f}；composition {tot_comp:+.4f}（负，抵消）；"
  f"within {tot_within:+.4f}。**差距是组内幅度差异，不是 cell 占比差异。**")
w("")
w("## 4. 0.54–1.40 区间拆开")
w("")
w("| 子集 | teacher n / frac | teacher ΔRKL | heldout n / frac | heldout ΔRKL | gap |")
w("|---|---:|---:|---:|---:|---:|")
for mv in (True, False):
    a = cT[(2, mv)]
    b = cH[(2, mv)]
    tag = "match" if mv else "mismatch"
    w(f"| {tag} | {a['n']:,} / {pf(a['frac'])} | {ff(a['mr'])} | "
      f"{b['n']:,} / {pf(b['frac'])} | {ff(b['mr'])} | "
      f"{ff(a['frac']*a['mr']-b['frac']*b['mr'])} |")
w("")
w("teacher 的 +0.230 是 match 的 +0.363 和 mismatch 的 +0.038 的加权平均；"
  "heldout 的 −0.121 是 match 的 +0.0115 和 mismatch 的 −0.233 的加权平均。"
  "两套的 match 占比不同（teacher 59.0% vs heldout 45.8%），但组内项仍然大于组成项。")
w("")
w("## 5. base 侧的二项/条件分解预览")
w("")
w("固定教师 top-1 token `a`，RKL 的精确分解为：")
w("")
w("`RKL(q||t) = B(q_a; t_a) + (1−q_a)·KL(q_B||t_B)`")
w("")
w("其中 `B(q_a;t_a)=q_a log(q_a/t_a)+(1−q_a)log((1−q_a)/(1−t_a))` 是 top-token vs 其余词的二项 RKL，"
  "第二项是其余词之间的条件 RKL。下表是 **base 学生**（训练前）的分解；"
  "arm 的同一分解需要重新打分（见下一节）。")
w("")
add_table(
    ["set", "base RKL bin", "top-1", "n", "p_S(t1_T)", "p_T(t1_T)",
     "base RKL", "binary / conditional"],
    base_rows,
)
w("预览：在高 KL match 格（0.54–1.40、1.40–4、>4），base RKL 大约一半来自 top-token "
  "二项项、一半来自条件尾部项（0.54–1.40 match：binary 0.387 / cond 0.484）。"
  "所以 teacher 上的额外损失不能只归因于“对共同首选词不自信”；条件尾部项也占很大份额。"
  "但训练前后各占多少，必须对 arm 重新打分才能知道。")
w("")
w("## 6. 概率分解需要重新打分")
w("")
w("- 现有 npz 只存了 base 的 `ps1/pt1/top1match`；teacher 轨迹没有存 base 的 "
  "`ps_at_t1/pt_at_s1`，也没有存 arm 的任何 top-1 概率。")
w("- 需要对已有 teacher/heldout 前缀重新跑 LH-FKL checkpoint，按位置保存："
  "`p_T(t1_T)`, `p_S(t1_T)` (base/arm), `p_S(t1_S)` (base/arm), "
  "以及 full-vocab 的 binary/conditional RKL。")
w("- 已准备脚本：`scripts/analysis/score_lh_fkl_top1_decomp.py`。"
  "在 GPU 机器上运行：")
w("")
w("```bash")
w("python -I scripts/analysis/score_lh_fkl_top1_decomp.py \\")
w("  --teacher-glob 'scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl' \\")
w("  --heldout-data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \\")
w("  --heldout-selected outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json \\")
w("  --base /root/autodl-tmp/models/models/Qwen3-1.7B \\")
w("  --arm outputs/bal_quad_20261128/lh_fkl/train/step_0200 \\")
w("  --out outputs/bal_quad_20261128/analysis_lh_fkl/top1_decomp.npz")
w("```")
w("")
w("- 脚本会按位置输出 binary/conditional 分解；然后可复用本报告的 bin×top-1 表，"
  "直接看 `Δbinary` 和 `Δconditional` 各占多少。")
w("")
w("## 7. 下一步")
w("")
w("1. **高 KL × match 的概率分解**：优先看 0.54–1.40 match（teacher +0.363 / heldout +0.0115）。"
  "如果 `Δbinary` 主导 → 学生降低了对共同首选词的置信度；"
  "如果 `Δconditional` 主导 → 学生把更多概率给了教师极少选择的备选词。")
w("2. **高 KL × mismatch**：优先看 1.40–4 mismatch（gap +0.0285）和 0.54–1.40 mismatch"
  "（teacher +0.038 / heldout −0.233）。比较 arm 的 `p_S(t1_T)` 和 `p_S(t1_S)` 相对 base 的变化；"
  "heldout 的优势是“更快把质量移到教师首选词”，还是“更快离开原来的错误首选词”。")
w("3. **同题生成验证**：同一批题目、相同长度预算，分别生成 teacher/student 轨迹，"
  "重跑以上交叉表和概率分解；如果差距消失 → prompt/长度；如果仍在 → 状态分布/模型差异。")
w("")
w("## 8. 产物")
w("")
w("- 图：`fig_cross_heatmap.png`。")
w("- 本报告：`CROSS_top1_kl_zh.md`。")
w("- 脚本：`scripts/analysis/analyze_lh_fkl_cross.py`；"
  "重跑：`python -I scripts/analysis/analyze_lh_fkl_cross.py`。")
w("")

(OUTDIR / "CROSS_top1_kl_zh.md").write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUTDIR / 'CROSS_top1_kl_zh.md'} ({len(L)} lines)")
