#!/usr/bin/env python
"""Distribution-level view of per-position KL changes on teacher trajectories.

Input is the merged npz written by ``eval_teacher_position_kl.py`` (base plus
all arms, e.g. ``outputs/bal_joint4_20261129/eval/teacher_position_kl.npz``).

For every arm (and its own loss) the report covers:

  - the base -> arm density shift: mean / median / P90 / P95 / P99 and the
    fraction of positions with KL > 1;
  - the paired per-position delta distribution: quantiles, improved / worsened
    fractions, gross positive / negative mass, and how much of the gross
    improvement mass comes from the top 1% / 5% / 10% largest moves;
  - mean delta and net mass by base-KL bin (where the change actually lives);
  - KL-bin flow: how many base-high (>1) positions fall below 1 and how many
    base-low (<0.1) positions are pushed above 0.1;
  - mean delta by full-vocab entropy quadrant and by response-position decile;
  - the cost on the other KL direction.

Example:
  python -I scripts/analysis/analyze_teacher_position_distribution.py \
    --positions outputs/bal_joint4_20261129/eval/teacher_position_kl.npz \
    --data-glob 'scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl' \
    --out-dir outputs/bal_joint4_20261129/teacher_position_distribution
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

ARMS = ["hh_rkl", "hh_fkl", "hl_rkl", "hl_fkl",
        "lh_rkl", "lh_fkl", "ll_rkl", "ll_fkl"]
QUADRANTS = ("HH", "HL", "LH", "LL")


def own_loss(arm: str) -> str:
    return "rkl" if arm.endswith("rkl") else "fkl"


def other_loss(arm: str) -> str:
    return "fkl" if own_loss(arm) == "rkl" else "rkl"


def arrays(d, arm):
    b = d[f"{own_loss(arm)}_base"].astype(np.float64)
    a = d[f"{own_loss(arm)}_{arm}"].astype(np.float64)
    return b, a


def dist_summary(b, a):
    d = b - a
    pos = d[d > 0]
    neg = -d[d < 0]
    order = np.argsort(-np.abs(d))[: max(1, int(0.01 * len(d)))]
    cum = np.cumsum(np.sort(pos)[::-1]) / max(pos.sum(), 1e-12)
    def share(frac):
        k = max(1, int(round(frac * len(d))))
        return float(cum[min(k, len(cum)) - 1])
    q = (0.5, 0.9, 0.95, 0.99)
    return {
        "n": int(len(d)),
        "base_mean": float(b.mean()),
        "arm_mean": float(a.mean()),
        "base_q": {f"P{int(x*100)}": float(np.quantile(b, x)) for x in q},
        "arm_q": {f"P{int(x*100)}": float(np.quantile(a, x)) for x in q},
        "base_frac_gt1": float((b > 1).mean()),
        "arm_frac_gt1": float((a > 1).mean()),
        "mean_delta": float(d.mean()),
        "median_delta": float(np.median(d)),
        "delta_q": {f"P{int(x*100)}": float(np.quantile(d, x))
                    for x in (0.1, 0.25, 0.75, 0.9, 0.99)},
        "improved_frac": float((d > 1e-9).mean()),
        "worsened_frac": float((d < -1e-9).mean()),
        "gross_pos_mass": float(pos.sum()),
        "gross_neg_mass": float(neg.sum()),
        "net_mass": float(d.sum()),
        "top1_share": share(0.01),
        "top5_share": share(0.05),
        "top10_share": share(0.10),
        "top1_mean_base_kl": float(b[order].mean()),
        "top1_improved_frac": float((d[order] > 0).mean()),
    }


def bin_table(b, d, edges, labels):
    rows = {}
    pm = d[d > 0].sum()
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        m = (b >= lo) & (b < hi)
        rows[lab] = {
            "n": int(m.sum()),
            "share_of_positions": float(m.mean()),
            "mean_delta": float(d[m].mean()) if m.any() else None,
            "net_mass": float(d[m].sum()),
            "share_of_gross_improvement": float(d[m][d[m] > 0].sum() / pm)
            if pm > 0 else None,
        }
    return rows


def flow(b, a):
    high = b > 1
    low = b < 0.1
    return {
        "base_high_n": int(high.sum()),
        "high_to_below1": float((a[high] < 1).mean()),
        "high_to_below01": float((a[high] < 0.1).mean()),
        "base_low_n": int(low.sum()),
        "low_to_above01": float((a[low] >= 0.1).mean()),
        "low_to_above1": float((a[low] >= 1).mean()),
        "net_high_count": int((a > 1).sum() - (b > 1).sum()),
    }


def pct(x):
    return "n/a" if x is None else f"{100 * x:+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--data-glob", default="",
                    help="teacher rollout jsonl glob for response lengths")
    ap.add_argument("--max-response", type=int, default=16384)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    d = np.load(args.positions, allow_pickle=True)
    hs = d[f"hs_{args.base_name}"].astype(np.float64)
    ht = d[f"ht_{args.base_name}"].astype(np.float64)
    quads = {
        "HH": (hs > 1.0) & (ht > 1.0),
        "HL": (hs > 1.0) & (ht < 1.0),
        "LH": (hs < 1.0) & (ht > 1.0),
        "LL": (hs < 1.0) & (ht < 1.0),
    }

    dec = None
    if args.data_glob:
        lengths = []
        for p in sorted(glob.glob(args.data_glob)):
            for line in open(p):
                r = json.loads(line)
                if r.get("response_ids"):
                    lengths.append(min(len(r["response_ids"]),
                                       args.max_response))
        lengths = np.asarray(lengths, dtype=np.float64)
        row = d["row"].astype(int)
        pos = d["pos"].astype(int)
        if len(lengths) > row.max():
            rel = pos / np.maximum(lengths[row], 1.0)
            dec = np.minimum((rel * 10).astype(int), 9)

    edges = [-np.inf, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, np.inf]
    labels = ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5",
              "0.5-1", "1-2", ">2"]
    qn = {name: int(m.sum()) for name, m in quads.items()}

    out = {"n_positions": int(len(hs)), "quadrant_n": qn, "arms": {}}
    for arm in args.arms:
        b, a = arrays(d, arm)
        delta = b - a
        rec = {
            "own_loss": own_loss(arm),
            "distribution": dist_summary(b, a),
            "base_kl_bins": bin_table(b, delta, edges, labels),
            "flow": flow(b, a),
            "quadrants": {},
            "other_loss": {},
        }
        for q, m in quads.items():
            rec["quadrants"][q] = {
                "n": qn[q],
                "mean_delta": float(delta[m].mean()),
                "improved_frac": float((delta[m] > 1e-9).mean()),
                "share_of_gross_improvement": float(
                    delta[m][delta[m] > 0].sum() / delta[delta > 0].sum()),
            }
        # 同一张表同时看两个 metric，而不是只看臂自己的 loss 方向
        for metric in ("rkl", "fkl"):
            mb = d[f"{metric}_base"].astype(np.float64)
            ma = d[f"{metric}_{arm}"].astype(np.float64)
            md = mb - ma
            rec[f"quadrants_{metric}"] = {}
            for q, m in quads.items():
                rec[f"quadrants_{metric}"][q] = {
                    "mean_delta": float(md[m].mean()),
                    "improved_frac": float((md[m] > 1e-9).mean()),
                }
        if dec is not None:
            rec["rel_pos_bins"] = {}
            for k in range(10):
                m = dec == k
                rec["rel_pos_bins"][f"{k*10}-{(k+1)*10}%"] = {
                    "n": int(m.sum()),
                    "mean_delta": float(delta[m].mean()),
                }
        ob = d[f"{other_loss(arm)}_base"].astype(np.float64)
        oa = d[f"{other_loss(arm)}_{arm}"].astype(np.float64)
        od = ob - oa
        rec["other_loss"] = {
            "metric": other_loss(arm),
            "mean_delta": float(od.mean()),
            "improved_frac": float((od > 1e-9).mean()),
            "worsened_frac": float((od < -1e-9).mean()),
        }
        if dec is not None:
            regions = {
                "late_any_high": (dec >= 5) & ((hs > 1) | (ht > 1)),
                "late_strict_hh": (dec >= 5) & (hs > 1) & (ht > 1),
                "late_teacher_high": (dec >= 5) & (ht > 1),
                "last30_any_high": (dec >= 7) & ((hs > 1) | (ht > 1)),
            }
            rec["residual_regions"] = {}
            total_mass = a.sum()
            total_gt1 = int((a > 1).sum())
            for name, m in regions.items():
                hi_base = b[m] > 1
                rec["residual_regions"][name] = {
                    "n": int(m.sum()),
                    "position_share": float(m.mean()),
                    "base_mean": float(b[m].mean()),
                    "arm_mean": float(a[m].mean()),
                    "reduction": float((b[m].mean() - a[m].mean())
                                       / b[m].mean()),
                    "residual_mass": float(a[m].sum()),
                    "residual_share": float(a[m].sum() / total_mass),
                    "arm_frac_gt1": float((a[m] > 1).mean()),
                    "share_of_all_arm_gt1": float(
                        (a[m] > 1).sum() / max(total_gt1, 1)),
                    "base_high_cleared": float((a[m][hi_base] < 1).mean())
                    if hi_base.any() else None,
                }
        out["arms"][arm] = rec

    if dec is not None:
        trend = {}
        for k in range(10):
            m = (dec == k) & ((hs > 1) | (ht > 1))
            means, gt1 = [], []
            for arm in args.arms:
                b, a = arrays(d, arm)
                means.append(float(a[m].mean()))
                gt1.append(float((a[m] > 1).mean()))
            trend[f"{k*10}-{(k+1)*10}%"] = {
                "n": int(m.sum()),
                "mean_arm_kl": float(np.mean(means)),
                "frac_gt1": float(np.mean(gt1)),
            }
        out["high_entropy_decile_trend"] = trend

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    L = [
        "# 教师轨迹逐位置 KL 的分布变化（各臂训练前 vs 后）",
        "",
        f"- 位置数：{out['n_positions']:,}；arms：{', '.join(args.arms)}",
        "- 每个臂只汇报它自己的 loss 方向（RKL 臂看 RKL，FKL 臂看 FKL）；"
        "Δ = KL(base) − KL(arm)，正值为更接近教师。",
        "- full-vocab 熵象限："
        + "，".join(f"{q}={qn[q]:,} ({100*qn[q]/out['n_positions']:.1f}%)"
                   for q in QUADRANTS),
        "",
    ]

    L += [
        "## 1. 分布位置与尾部：base → arm",
        "",
        "| arm | loss | base mean | arm mean | base P50 / P90 / P95 / P99 "
        "| arm P50 / P90 / P95 / P99 | base>1 | arm>1 |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ]
    for arm in args.arms:
        s = out["arms"][arm]["distribution"]
        bq = " / ".join(f"{s['base_q'][k]:.3f}"
                        for k in ("P50", "P90", "P95", "P99"))
        aq = " / ".join(f"{s['arm_q'][k]:.3f}"
                        for k in ("P50", "P90", "P95", "P99"))
        L.append(f"| {arm} | {own_loss(arm).upper()} | {s['base_mean']:.4f} | "
                 f"{s['arm_mean']:.4f} | {bq} | {aq} | "
                 f"{100*s['base_frac_gt1']:.2f}% | "
                 f"{100*s['arm_frac_gt1']:.2f}% |")

    L += [
        "",
        "## 2. 逐位置 Δ 的分布：改善是宽还是窄",
        "",
        "| arm | mean Δ | med Δ | P10 | P25 | P75 | P90 | P99 "
        "| 改善/恶化位置 | +质量 | −质量 | 净 | top1% 贡献 | top5% 贡献 | top10% 贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in args.arms:
        s = out["arms"][arm]["distribution"]
        L.append(
            f"| {arm} | {s['mean_delta']:+.4f} | {s['median_delta']:+.4f} | "
            f"{s['delta_q']['P10']:+.3f} | {s['delta_q']['P25']:+.3f} | "
            f"{s['delta_q']['P75']:+.3f} | {s['delta_q']['P90']:+.3f} | "
            f"{s['delta_q']['P99']:+.3f} | "
            f"{100*s['improved_frac']:.1f}% / {100*s['worsened_frac']:.1f}% | "
            f"{s['gross_pos_mass']:.0f} | {s['gross_neg_mass']:.0f} | "
            f"{s['net_mass']:+.0f} | {100*s['top1_share']:.1f}% | "
            f"{100*s['top5_share']:.1f}% | {100*s['top10_share']:.1f}% |")

    L += [
        "",
        "top1/5/10% 贡献 = 按 |Δ| 取最大的位置，其改善质量占全部改善质量的份额。",
        "",
        "## 3. 按 base KL 分档：变化住在哪里",
        "",
        "每格为 Δ 均值（正=改善）；括号内为该档占全部改善质量的份额。",
        "第一档包含数值上的微小负值（KL 浮点噪声）。",
        "",
        "| arm | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for arm in args.arms:
        cells = []
        for lab in labels:
            r = out["arms"][arm]["base_kl_bins"][lab]
            cells.append(f"{r['mean_delta']:+.3f} "
                         f"({100*r['share_of_gross_improvement']:.0f}%)")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")

    L += [
        "",
        "## 4. KL 分档流动：有多少位置跨档",
        "",
        "| arm | base>1 n | base>1 → <1 | base>1 → <0.1 "
        "| base<0.1 n | base<0.1 → ≥0.1 | base<0.1 → ≥1 | >1 位置净变化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in args.arms:
        f = out["arms"][arm]["flow"]
        L.append(
            f"| {arm} | {f['base_high_n']:,} | "
            f"{100*f['high_to_below1']:.1f}% | "
            f"{100*f['high_to_below01']:.1f}% | "
            f"{f['base_low_n']:,} | {100*f['low_to_above01']:.2f}% | "
            f"{100*f['low_to_above1']:.2f}% | {f['net_high_count']:+,} |")

    L += [
        "",
        "## 5. 按 full-vocab 熵象限：ΔRKL 与 ΔFKL（Δ 均值 / 改善位置比例）",
        "",
        "所有臂都同时看两个 metric，不按各自训练 loss 方向筛选。",
        "",
        "### 5a. ΔRKL（base − arm）",
        "",
        "| arm | " + " | ".join(QUADRANTS) + " |",
        "|---|" + "---:|" * len(QUADRANTS),
    ]
    for arm in args.arms:
        cells = []
        for q in QUADRANTS:
            r = out["arms"][arm]["quadrants_rkl"][q]
            cells.append(f"{r['mean_delta']:+.3f} / "
                         f"{100*r['improved_frac']:.0f}%")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += [
        "",
        "### 5b. ΔFKL（base − arm）",
        "",
        "| arm | " + " | ".join(QUADRANTS) + " |",
        "|---|" + "---:|" * len(QUADRANTS),
    ]
    for arm in args.arms:
        cells = []
        for q in QUADRANTS:
            r = out["arms"][arm]["quadrants_fkl"][q]
            cells.append(f"{r['mean_delta']:+.3f} / "
                         f"{100*r['improved_frac']:.0f}%")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")

    if dec is not None:
        L += [
            "",
            "## 6. 响应内相对位置（Δ 均值）",
            "",
            "| arm | " + " | ".join(f"{k*10}-{(k+1)*10}%" for k in range(10))
            + " |",
            "|---|" + "---:|" * 10,
        ]
        for arm in args.arms:
            cells = [f"{out['arms'][arm]['rel_pos_bins'][k]['mean_delta']:+.3f}"
                     for k in out["arms"][arm]["rel_pos_bins"]]
            L.append(f"| {arm} | " + " | ".join(cells) + " |")

    L += [
        "",
        "## 7. 另一方向的代价",
        "",
        "| arm | 另一 metric | Δ 均值 | 改善/恶化位置 |",
        "|---|---|---:|---:|",
    ]
    for arm in args.arms:
        r = out["arms"][arm]["other_loss"]
        L.append(f"| {arm} | {r['metric'].upper()} | {r['mean_delta']:+.4f} | "
                 f"{100*r['improved_frac']:.1f}% / "
                 f"{100*r['worsened_frac']:.1f}% |")

    if dec is not None:
        L += [
            "",
            "## 8. 中后段高熵区的残留（rel≥50% 且 H_S>1 或 H_T>1）",
            "",
            "该区域占全部教师轨迹位置的 "
            f"{100*out['arms'][args.arms[0]]['residual_regions']['late_any_high']['position_share']:.2f}%；"
            "“残留”指训练后 arm 的 KL 绝对质量。",
            "",
            "| arm | n | 位置占比 | base → arm 均值 | 降幅 | 残留质量 | 占总残留 | arm KL>1 | 占全部>1位置 | base>1→<1 |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in args.arms:
            r = out["arms"][arm]["residual_regions"]["late_any_high"]
            L.append(
                f"| {arm} | {r['n']:,} | {100*r['position_share']:.2f}% | "
                f"{r['base_mean']:.3f} → {r['arm_mean']:.3f} | "
                f"{100*r['reduction']:+.1f}% | {r['residual_mass']:.0f} | "
                f"{100*r['residual_share']:.1f}% | "
                f"{100*r['arm_frac_gt1']:.1f}% | "
                f"{100*r['share_of_all_arm_gt1']:.1f}% | "
                f"{100*r['base_high_cleared']:.1f}% |")
        L += [
            "",
            "更窄的区域（同一相对位置 ≥50%，但只取更严的熵定义）：",
            "",
            "| 区域 | 位置占比（约） | 各臂残留质量占比 | 各臂 arm KL>1 比例 |",
            "|---|---:|---|---|",
            "| late & strict HH（H_S,T>1） | 3.3% | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['late_strict_hh']['residual_share']:.1f}%"
                for a in args.arms)
            + " | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['late_strict_hh']['arm_frac_gt1']:.0f}%"
                for a in args.arms)
            + " |",
            "| late & H_T>1 | 4.1% | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['late_teacher_high']['residual_share']:.1f}%"
                for a in args.arms)
            + " | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['late_teacher_high']['arm_frac_gt1']:.0f}%"
                for a in args.arms)
            + " |",
            "| last 30% & any high | 4.4% | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['last30_any_high']['residual_share']:.1f}%"
                for a in args.arms)
            + " | "
            + "，".join(
                f"{100*out['arms'][a]['residual_regions']['last30_any_high']['arm_frac_gt1']:.0f}%"
                for a in args.arms)
            + " |",
            "",
            "表内顺序为：" + "，".join(args.arms) + "。",
            "",
            "### 任一高熵位置按响应十分位的残留趋势（8 臂平均）",
            "",
            "| 位置 | n | arm KL 均值 | KL>1 比例 |",
            "|---|---:|---:|---:|",
        ]
        for lab, r in out["high_entropy_decile_trend"].items():
            L.append(f"| {lab} | {r['n']:,} | {r['mean_arm_kl']:.3f} | "
                     f"{100*r['frac_gt1']:.1f}% |")

    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out_dir/'REPORT_zh.md'} and summary.json")


if __name__ == "__main__":
    main()
