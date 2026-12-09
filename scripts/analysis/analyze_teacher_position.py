#!/usr/bin/env python
"""Detailed per-position KL changes on teacher-generated trajectories.

Reads the npz from ``eval_teacher_position_kl.py`` and tests, per benchmark,
whether held-out improvements concentrate in positions that resemble the
training mask (H_S<1, H_T>1, RKL>0.2), and how they vary with base RKL.

Example:
  python -I scripts/analysis/analyze_teacher_position.py \
    --positions outputs/heldout_positions/teacher_stu_low_rkl_sample150.npz \
    --out-dir outputs/heldout_positions/teacher_stu_low_rkl_sample150_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pct(x):
    return f"{100 * x:+.1f}%"


def stats(mask, rb, ra, fb, fa):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    rd = rb[mask] - ra[mask]
    fd = fb[mask] - fa[mask]
    return {
        "n": n,
        "rkl_base": float(rb[mask].mean()),
        "rkl_arm": float(ra[mask].mean()),
        "rkl_red": float((rb[mask].mean() - ra[mask].mean())
                         / rb[mask].mean()),
        "rkl_imp": float((rd > 1e-9).mean()),
        "rkl_wor": float((rd < -1e-9).mean()),
        "fkl_base": float(fb[mask].mean()),
        "fkl_arm": float(fa[mask].mean()),
        "fkl_red": float((fb[mask].mean() - fa[mask].mean())
                         / fb[mask].mean()),
        "fkl_imp": float((fd > 1e-9).mean()),
        "fkl_wor": float((fd < -1e-9).mean()),
    }


def fmt(s):
    if s["n"] == 0:
        return "| 0 | - | - | - | - | - | - |"
    return (f"| {s['n']:,} | {s['rkl_base']:.4f} → {s['rkl_arm']:.4f} | "
            f"{pct(s['rkl_red'])} | {100 * s['rkl_imp']:.1f}% / "
            f"{100 * s['rkl_wor']:.1f}% | "
            f"{s['fkl_base']:.4f} → {s['fkl_arm']:.4f} | "
            f"{pct(s['fkl_red'])} | {100 * s['fkl_imp']:.1f}% / "
            f"{100 * s['fkl_wor']:.1f}% |")


def target_stats(mask, hs, ht, rb, ra, fb, fa, rkl_gt=0.2,
                 hs_lt=1.0, ht_gt=1.0):
    target = mask & (hs < hs_lt) & (ht > ht_gt) & (rb > rkl_gt)
    return stats(target, rb, ra, fb, fa), stats(mask & ~target, rb, ra, fb, fa)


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
    rb = d[f"rkl_{args.base_name}"].astype(np.float64)
    ra = d[f"rkl_{args.model_name}"].astype(np.float64)
    fb = d[f"fkl_{args.base_name}"].astype(np.float64)
    fa = d[f"fkl_{args.model_name}"].astype(np.float64)
    hs = d[f"hs_{args.base_name}"].astype(np.float64)
    ht = d[f"ht_{args.base_name}"].astype(np.float64)
    match = d[f"top1match_{args.base_name}"].astype(bool)
    bid = d["bench_id"].astype(int)
    benches = [str(x) for x in d["benches"]]
    n = len(rb)

    target = (hs < args.target_hs) & (ht > args.target_ht) & (rb > args.target_rkl)
    dist = (np.maximum(hs - 1.0, 0.0) + np.maximum(1.0 - ht, 0.0))
    dist_bins = [
        ("d=0（区域内）", dist == 0),
        ("0<d≤0.25", (dist > 0) & (dist <= 0.25)),
        ("0.25<d≤0.5", (dist > 0.25) & (dist <= 0.5)),
        ("0.5<d≤1", (dist > 0.5) & (dist <= 1.0)),
        ("d>1", dist > 1.0),
    ]

    reports = {}
    for i, bench in enumerate(benches):
        bm = bid == i
        t, nt = target_stats(bm, hs, ht, rb, ra, fb, fa,
                             args.target_rkl, args.target_hs, args.target_ht)
        bins = {}
        for name, dm in dist_bins:
            bins[name] = stats(bm & (rb > args.target_rkl) & dm,
                               rb, ra, fb, fa)
        reports[bench] = {"target": t, "non_target": nt, "bins": bins}
    all_t, all_nt = target_stats(np.ones(n, bool), hs, ht, rb, ra, fb, fa,
                                 args.target_rkl, args.target_hs,
                                 args.target_ht)
    all_bins = {}
    for name, dm in dist_bins:
        all_bins[name] = stats((rb > args.target_rkl) & dm, rb, ra, fb, fa)
    all_stats = stats(np.ones(n, bool), rb, ra, fb, fa)

    out = {
        "n_positions": int(n),
        "n_rows": int(len(np.unique(d["row"]))) if "row" in d else None,
        "benches": benches,
        "overall": all_stats,
        "target": all_t,
        "non_target": all_nt,
        "distance_bins": all_bins,
        "per_bench": reports,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    L = [
        "# 教师生成轨迹：逐位置 KL 变化是否与训练分布相关",
        "",
        f"- 模型：`{args.model_name}` vs `{args.base_name}`",
        f"- 位置数：{n:,}；benchmarks：{', '.join(benches)}",
        "- 逐位置全词表；熵/目标区域用 full-vocab 口径。",
        f"- 目标相似：H_S<{args.target_hs}, H_T>{args.target_ht}, "
        f"base RKL>{args.target_rkl}。",
        "",
        "## 0. 分 benchmark：目标相似 vs 非目标",
        "",
        "| bench | 分组 | n | RKL base → arm | RKL 降幅 | RKL 改善/恶化 | "
        "FKL base → arm | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bench in benches:
        rec = reports[bench]
        L.append(f"| {bench} | 目标相似 {fmt(rec['target'])}")
        L.append(f"| {bench} | 非目标 {fmt(rec['non_target'])}")
    L.append(f"| 全部 | 目标相似 {fmt(all_t)}")
    L.append(f"| 全部 | 非目标 {fmt(all_nt)}")
    L.append(f"| 全部 | 总体 {fmt(all_stats)}")

    L += [
        "",
        "## 1. 分 benchmark：按到目标熵区域的距离（base RKL>阈值内）",
        "",
        "| bench | 距离 | n | RKL 降幅 | RKL 改善 | FKL 降幅 | FKL 改善 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for bench in benches:
        for name, _ in dist_bins:
            s = reports[bench]["bins"][name]
            if s["n"] == 0:
                continue
            L.append(f"| {bench} | {name} | {s['n']:,} | "
                     f"{pct(s['rkl_red'])} | {100 * s['rkl_imp']:.1f}% | "
                     f"{pct(s['fkl_red'])} | {100 * s['fkl_imp']:.1f}% |")
    for name, _ in dist_bins:
        s = all_bins[name]
        if s["n"] == 0:
            continue
        L.append(f"| 全部 | {name} | {s['n']:,} | {pct(s['rkl_red'])} | "
                 f"{100 * s['rkl_imp']:.1f}% | {pct(s['fkl_red'])} | "
                 f"{100 * s['fkl_imp']:.1f}% |")

    L += [
        "",
        "## 2. 读法",
        "",
        "- 若“目标相似”在三个 benchmark 上都优于非目标，说明教师轨迹与"
        "repl64 一致：改善集中在训练分布附近。",
        "- 若距离越远改善越弱，且该趋势在每个 benchmark 内成立，说明"
        "不是某个 benchmark 的偶然。",
        "- base RKL 阈值内的比较控制了“难位置”这一混杂因素。",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"overall": all_stats, "target": all_t,
                      "non_target": all_nt, "distance_bins": all_bins},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
