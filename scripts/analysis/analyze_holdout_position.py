#!/usr/bin/env python
"""Detailed per-position KL changes on held-out trajectories.

Reads the npz written by ``eval_holdout_position_kl.py`` and breaks the
aggregate held-out number into:

  * base-RKL bands (<0.01, 0.01-0.1, 0.1-1, >1);
  * base-FKL bands;
  * full-vocab entropy quadrants at H_S/H_T = 1.0;
  * positions that look like the training target
    (H_S<1, H_T>1, RKL>0.2) vs the rest;
  * teacher-top1 match vs mismatch;
  * per-trajectory behaviour (how many of the 64 held-out trajectories
    improve/worsen, best/worst trajectories).

For each group the report shows the mean reduction, the median per-position
absolute KL drop, the fraction of positions improved/worsened, and the
contribution to the total KL drop.

Example:
  python -I scripts/analysis/analyze_holdout_position.py \
    --positions outputs/heldout_positions/stu_low_rkl.npz \
    --out-dir outputs/heldout_positions/stu_low_rkl_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RKL_BANDS = [
    ("<0.01", 0.0, 0.01),
    ("0.01-0.1", 0.01, 0.1),
    ("0.1-1", 0.1, 1.0),
    (">1", 1.0, float("inf")),
]


def pct(x):
    return f"{100 * x:+.1f}%"


def q(a, p):
    return float(np.quantile(a, p)) if len(a) else float("nan")


def group_stats(mask, rkl_b, rkl_a, fkl_b, fkl_a, total_r_drop, total_f_drop):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    rb, ra = rkl_b[mask], rkl_a[mask]
    fb, fa = fkl_b[mask], fkl_a[mask]
    rd = rb - ra
    fd = fb - fa
    rel_r = (rb - ra) / rb
    rel_f = (fb - fa) / fb
    rel_r = rel_r[rb > 0.01]
    rel_f = rel_f[fb > 0.01]
    return {
        "n": n,
        "rkl_base_mean": float(rb.mean()),
        "rkl_arm_mean": float(ra.mean()),
        "rkl_mean_reduction": float((rb.mean() - ra.mean()) / rb.mean()),
        "rkl_abs_median": q(rd, 0.5),
        "rkl_abs_q25": q(rd, 0.25),
        "rkl_abs_q75": q(rd, 0.75),
        "rkl_improved_frac": float((rd > 1e-9).mean()),
        "rkl_worsened_frac": float((rd < -1e-9).mean()),
        "rkl_rel_median": q(rel_r, 0.5),
        "rkl_rel_q10": q(rel_r, 0.1),
        "rkl_rel_q90": q(rel_r, 0.9),
        "rkl_drop_sum": float(rd.sum()),
        "rkl_contrib": (float(rd.sum() / total_r_drop)
                        if total_r_drop else float("nan")),
        "fkl_base_mean": float(fb.mean()),
        "fkl_arm_mean": float(fa.mean()),
        "fkl_mean_reduction": float((fb.mean() - fa.mean()) / fb.mean()),
        "fkl_abs_median": q(fd, 0.5),
        "fkl_abs_q25": q(fd, 0.25),
        "fkl_abs_q75": q(fd, 0.75),
        "fkl_improved_frac": float((fd > 1e-9).mean()),
        "fkl_worsened_frac": float((fd < -1e-9).mean()),
        "fkl_rel_median": q(rel_f, 0.5),
        "fkl_rel_q10": q(rel_f, 0.1),
        "fkl_rel_q90": q(rel_f, 0.9),
        "fkl_drop_sum": float(fd.sum()),
        "fkl_contrib": (float(fd.sum() / total_f_drop)
                        if total_f_drop else float("nan")),
    }


def fmt_rkl_row(label, s):
    return (f"| {label} | {s['n']:,} | {s['rkl_base_mean']:.4f} | "
            f"{s['rkl_arm_mean']:.4f} | {pct(s['rkl_mean_reduction'])} | "
            f"{s['rkl_abs_median']:+.4f} [{s['rkl_abs_q25']:+.4f}, "
            f"{s['rkl_abs_q75']:+.4f}] | "
            f"{100 * s['rkl_improved_frac']:.1f}% / "
            f"{100 * s['rkl_worsened_frac']:.1f}% | "
            f"{100 * s['rkl_contrib']:.1f}% |")


def fmt_fkl_row(label, s):
    return (f"| {label} | {s['n']:,} | {s['fkl_base_mean']:.4f} | "
            f"{s['fkl_arm_mean']:.4f} | {pct(s['fkl_mean_reduction'])} | "
            f"{s['fkl_abs_median']:+.4f} [{s['fkl_abs_q25']:+.4f}, "
            f"{s['fkl_abs_q75']:+.4f}] | "
            f"{100 * s['fkl_improved_frac']:.1f}% / "
            f"{100 * s['fkl_worsened_frac']:.1f}% | "
            f"{100 * s['fkl_contrib']:.1f}% |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--model-name", default="arm")
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--target-hs", type=float, default=1.0)
    ap.add_argument("--target-ht", type=float, default=1.0)
    ap.add_argument("--target-rkl", type=float, default=0.2)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    d = np.load(args.positions)
    rkl_b = d[f"rkl_{args.base_name}"].astype(np.float64)
    rkl_a = d[f"rkl_{args.model_name}"].astype(np.float64)
    fkl_b = d[f"fkl_{args.base_name}"].astype(np.float64)
    fkl_a = d[f"fkl_{args.model_name}"].astype(np.float64)
    hs = d[f"hs_{args.base_name}"].astype(np.float64)
    ht = d[f"ht_{args.base_name}"].astype(np.float64)
    match = d[f"top1match_{args.base_name}"].astype(bool)
    traj = d["traj"]
    pos = d["pos"]
    n = len(rkl_b)
    total_r = float((rkl_b - rkl_a).sum())
    total_f = float((fkl_b - fkl_a).sum())

    groups = {}
    for name, lo, hi in RKL_BANDS:
        m = (rkl_b >= lo) & (rkl_b < hi)
        groups[f"rklband:{name}"] = group_stats(
            m, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    for name, lo, hi in RKL_BANDS:
        m = (fkl_b >= lo) & (fkl_b < hi)
        groups[f"fklband:{name}"] = group_stats(
            m, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    quadrants = {
        "HS<1,HT<1": (hs < 1.0) & (ht < 1.0),
        "HS<1,HT>=1": (hs < 1.0) & (ht >= 1.0),
        "HS>=1,HT<1": (hs >= 1.0) & (ht < 1.0),
        "HS>=1,HT>=1": (hs >= 1.0) & (ht >= 1.0),
    }
    for name, m in quadrants.items():
        groups[f"quad:{name}"] = group_stats(
            m, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    target = ((hs < args.target_hs) & (ht > args.target_ht)
              & (rkl_b > args.target_rkl))
    groups["target"] = group_stats(
        target, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    groups["non_target"] = group_stats(
        ~target, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    groups["top1match"] = group_stats(
        match, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    groups["top1mismatch"] = group_stats(
        ~match, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
    groups["all"] = group_stats(
        np.ones(n, dtype=bool), rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)

    # Per-trajectory summary.
    per_traj = []
    for t in np.unique(traj):
        m = traj == t
        s = group_stats(m, rkl_b, rkl_a, fkl_b, fkl_a, total_r, total_f)
        s["traj"] = int(t)
        s["n_positions"] = int(m.sum())
        per_traj.append(s)
    r_red = np.array([s["rkl_mean_reduction"] for s in per_traj])
    f_red = np.array([s["fkl_mean_reduction"] for s in per_traj])
    traj_summary = {
        "n_traj": len(per_traj),
        "rkl_improved": int((r_red > 0).sum()),
        "rkl_worsened": int((r_red <= 0).sum()),
        "rkl_reduction_median": q(r_red, 0.5),
        "rkl_reduction_q10": q(r_red, 0.1),
        "rkl_reduction_q90": q(r_red, 0.9),
        "fkl_improved": int((f_red > 0).sum()),
        "fkl_worsened": int((f_red <= 0).sum()),
        "fkl_reduction_median": q(f_red, 0.5),
        "fkl_reduction_q10": q(f_red, 0.1),
        "fkl_reduction_q90": q(f_red, 0.9),
        "best_rkl": max(per_traj, key=lambda s: s["rkl_mean_reduction"]),
        "worst_rkl": min(per_traj, key=lambda s: s["rkl_mean_reduction"]),
        "best_fkl": max(per_traj, key=lambda s: s["fkl_mean_reduction"]),
        "worst_fkl": min(per_traj, key=lambda s: s["fkl_mean_reduction"]),
    }

    out = {
        "n_positions": n,
        "model": args.model_name,
        "base": args.base_name,
        "target_definition": {
            "hs_lt": args.target_hs, "ht_gt": args.target_ht,
            "rkl_gt": args.target_rkl,
            "note": "full-vocab entropies; training mask used top-60 union",
        },
        "n_target": int(target.sum()),
        "groups": groups,
        "per_traj": per_traj,
        "traj_summary": traj_summary,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    L = [
        "# Held-out 逐位置 KL 变化（不是整体均值）",
        "",
        f"- 模型：`{args.model_name}` vs `{args.base_name}`",
        f"- 位置数：{n:,}",
        f"- 逐位置全词表；熵/目标区域用 full-vocab 口径"
        f"（训练 mask 用的是 top-60 union，略有差异）。",
        f"- 目标相似位置（H_S<{args.target_hs}, H_T>{args.target_ht}, "
        f"base RKL>{args.target_rkl}）：{int(target.sum()):,} 个。",
        "",
        "## 0. 整体（仅作基准）",
        "",
        "| 指标 | base 均值 | arm 均值 | 均值降幅 | 逐位置绝对变化中位数 "
        "[IQR] | 改善 / 恶化位置占比 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| RKL | {groups['all']['rkl_base_mean']:.4f} | "
        f"{groups['all']['rkl_arm_mean']:.4f} | "
        f"{pct(groups['all']['rkl_mean_reduction'])} | "
        f"{groups['all']['rkl_abs_median']:+.4f} "
        f"[{groups['all']['rkl_abs_q25']:+.4f}, "
        f"{groups['all']['rkl_abs_q75']:+.4f}] | "
        f"{100 * groups['all']['rkl_improved_frac']:.1f}% / "
        f"{100 * groups['all']['rkl_worsened_frac']:.1f}% |",
        f"| FKL | {groups['all']['fkl_base_mean']:.4f} | "
        f"{groups['all']['fkl_arm_mean']:.4f} | "
        f"{pct(groups['all']['fkl_mean_reduction'])} | "
        f"{groups['all']['fkl_abs_median']:+.4f} "
        f"[{groups['all']['fkl_abs_q25']:+.4f}, "
        f"{groups['all']['fkl_abs_q75']:+.4f}] | "
        f"{100 * groups['all']['fkl_improved_frac']:.1f}% / "
        f"{100 * groups['all']['fkl_worsened_frac']:.1f}% |",
        "",
        "## 1. RKL：按 base RKL 分档",
        "",
        "| base RKL | n | base 均值 | arm 均值 | 均值降幅 | "
        "逐位置绝对变化中位数 [IQR] | 改善 / 恶化 | 对总 RKL 降幅贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in RKL_BANDS:
        L.append(fmt_rkl_row(name, groups[f"rklband:{name}"]))
    L += [
        "",
        "## 2. RKL：按熵象限（full-vocab，阈值 1.0）",
        "",
        "| 象限 | n | base 均值 | arm 均值 | 均值降幅 | "
        "逐位置绝对变化中位数 [IQR] | 改善 / 恶化 | 对总 RKL 降幅贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in quadrants:
        L.append(fmt_rkl_row(name, groups[f"quad:{name}"]))
    L += [
        "",
        "## 3. RKL：目标相似位置 vs 其他 / top1 一致与否",
        "",
        "| 分组 | n | base 均值 | arm 均值 | 均值降幅 | "
        "逐位置绝对变化中位数 [IQR] | 改善 / 恶化 | 对总 RKL 降幅贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("target", "目标相似"), ("non_target", "非目标"),
                       ("top1match", "top1 一致"), ("top1mismatch", "top1 不一致")]:
        L.append(fmt_rkl_row(label, groups[key]))
    L += [
        "",
        "## 4. FKL：按 base FKL 分档",
        "",
        "| base FKL | n | base 均值 | arm 均值 | 均值降幅 | "
        "逐位置绝对变化中位数 [IQR] | 改善 / 恶化 | 对总 FKL 降幅贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _ in RKL_BANDS:
        L.append(fmt_fkl_row(name, groups[f"fklband:{name}"]))
    L += [
        "",
        "## 5. FKL：按熵象限 / 目标 / top1",
        "",
        "| 分组 | n | base 均值 | arm 均值 | 均值降幅 | "
        "逐位置绝对变化中位数 [IQR] | 改善 / 恶化 | 对总 FKL 降幅贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in quadrants:
        L.append(fmt_fkl_row(name, groups[f"quad:{name}"]))
    for key, label in [("target", "目标相似"), ("non_target", "非目标"),
                       ("top1match", "top1 一致"), ("top1mismatch", "top1 不一致")]:
        L.append(fmt_fkl_row(label, groups[key]))

    ts = traj_summary
    L += [
        "",
        "## 6. 逐轨迹（64 条 heldout）",
        "",
        f"- RKL：{ts['rkl_improved']}/{ts['n_traj']} 条轨迹均值改善；"
        f"逐轨迹降幅中位数 {pct(ts['rkl_reduction_median'])}，"
        f"q10/q90 = {pct(ts['rkl_reduction_q10'])} / "
        f"{pct(ts['rkl_reduction_q90'])}。",
        f"- FKL：{ts['fkl_improved']}/{ts['n_traj']} 条轨迹均值改善；"
        f"逐轨迹降幅中位数 {pct(ts['fkl_reduction_median'])}，"
        f"q10/q90 = {pct(ts['fkl_reduction_q10'])} / "
        f"{pct(ts['fkl_reduction_q90'])}。",
        "",
        f"- RKL 最好 traj {ts['best_rkl']['traj']}："
        f"{pct(ts['best_rkl']['rkl_mean_reduction'])}"
        f"（{ts['best_rkl']['n_positions']} 位置）；"
        f"最差 traj {ts['worst_rkl']['traj']}："
        f"{pct(ts['worst_rkl']['rkl_mean_reduction'])}"
        f"（{ts['worst_rkl']['n_positions']} 位置）。",
        f"- FKL 最好 traj {ts['best_fkl']['traj']}："
        f"{pct(ts['best_fkl']['fkl_mean_reduction'])}；"
        f"最差 traj {ts['worst_fkl']['traj']}："
        f"{pct(ts['worst_fkl']['fkl_mean_reduction'])}。",
        "",
        "## 7. 读法",
        "",
        "- 均值降幅由高 KL 位置主导；看“逐位置绝对变化中位数”和"
        "“改善/恶化占比”更接近典型位置。",
        "- 如果低 RKL 档位出现恶化，说明整体均值改善是由少数高 KL 位置"
        "抵消了多数低 KL 位置的小幅变差。",
        "- 目标相似位置是 heldout 中与训练 mask 最接近的一批；"
        "它和非目标的差异反映训练是否真的迁移到了同类位置。",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(json.dumps({
        "n_positions": n,
        "n_target": int(target.sum()),
        "groups": groups,
        "traj_summary": {k: v for k, v in traj_summary.items()
                         if not k.startswith(("best_", "worst_"))},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
