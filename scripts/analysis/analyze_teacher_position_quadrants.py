#!/usr/bin/env python
"""Overall + local analysis of per-position KL on teacher-generated trajectories.

Input is the npz written by ``eval_teacher_position_kl.py`` with a ``base``
model and one arm.  Reports, for RKL and FKL:

  - overall and per benchmark: base -> arm mean, relative reduction,
    improved / worsened position fraction;
  - the arm's training-like entropy quadrant (optionally with base RKL
    threshold) vs the rest, per benchmark;
  - all four full-vocab entropy quadrants (the training mask used top-60
    union entropy, so this is an approximation);
  - distance bins to the target entropy quadrant;
  - base-RKL bins and each bin's share of the total absolute reduction;
  - relative position in the response (deciles);
  - base top1 match / mismatch.

Example:
  python -I scripts/analysis/analyze_teacher_position_quadrants.py \
    --positions outputs/bal_quad_20261128/early_eval/teacher_position_kl_hh_rkl.npz \
    --model-name hh_rkl --target-quadrant HH --target-rkl 0.2 \
    --data-glob 'scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl' \
    --out-dir outputs/bal_quad_20261128/early_eval/hh_rkl_report
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def stats(mask, rb, ra, fb, fa):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    rd = rb[mask] - ra[mask]
    fd = fb[mask] - fa[mask]
    rb_m = float(rb[mask].mean())
    ra_m = float(ra[mask].mean())
    fb_m = float(fb[mask].mean())
    fa_m = float(fa[mask].mean())
    return {
        "n": n,
        "rkl_base": rb_m,
        "rkl_arm": ra_m,
        "rkl_abs_drop": float(rd.sum()),
        "rkl_red": (rb_m - ra_m) / rb_m if rb_m != 0 else None,
        "rkl_imp": float((rd > 1e-9).mean()),
        "rkl_wor": float((rd < -1e-9).mean()),
        "fkl_base": fb_m,
        "fkl_arm": fa_m,
        "fkl_abs_drop": float(fd.sum()),
        "fkl_red": (fb_m - fa_m) / fb_m if fb_m != 0 else None,
        "fkl_imp": float((fd > 1e-9).mean()),
        "fkl_wor": float((fd < -1e-9).mean()),
    }


def pct(x):
    return "n/a" if x is None else f"{100 * x:+.1f}%"


def row_md(name, s):
    if s["n"] == 0:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    return (f"| {name} | {s['n']:,} | {s['rkl_base']:.4f} → {s['rkl_arm']:.4f} | "
            f"{pct(s['rkl_red'])} | {100 * s['rkl_imp']:.1f}% / "
            f"{100 * s['rkl_wor']:.1f}% | "
            f"{s['fkl_base']:.4f} → {s['fkl_arm']:.4f} | "
            f"{pct(s['fkl_red'])} | {100 * s['fkl_imp']:.1f}% / "
            f"{100 * s['fkl_wor']:.1f}% |")


def quadrant_masks(hs, ht):
    return {
        "HH": (hs > 1.0) & (ht > 1.0),
        "HL": (hs > 1.0) & (ht < 1.0),
        "LH": (hs < 1.0) & (ht > 1.0),
        "LL": (hs < 1.0) & (ht < 1.0),
    }


def target_distance(quadrant, hs, ht):
    if quadrant == "HH":
        return np.maximum(1.0 - hs, 0.0) + np.maximum(1.0 - ht, 0.0)
    if quadrant == "HL":
        return np.maximum(1.0 - hs, 0.0) + np.maximum(ht - 1.0, 0.0)
    if quadrant == "LH":
        return np.maximum(hs - 1.0, 0.0) + np.maximum(1.0 - ht, 0.0)
    return np.maximum(hs - 1.0, 0.0) + np.maximum(ht - 1.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--model-name", default="arm")
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--target-quadrant", choices=["HH", "HL", "LH", "LL"],
                    default="HH")
    ap.add_argument("--target-rkl", type=float, default=0.2,
                    help="base RKL floor for the training-like region")
    ap.add_argument("--data-glob", default="")
    ap.add_argument("--max-response", type=int, default=16384)
    ap.add_argument("--max-rows-per-bench", type=int, default=0,
                    help="must match eval_teacher_position_kl.py if it sampled")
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

    # per-row response lengths, for relative-position bins
    rel = None
    if args.data_glob:
        paths = sorted(glob.glob(args.data_glob))
        lengths = []
        for p in paths:
            bench_lengths = []
            for line in open(p):
                r = json.loads(line)
                if r.get("response_ids"):
                    bench_lengths.append(
                        min(len(r["response_ids"]), args.max_response))
            if args.max_rows_per_bench:
                bench_lengths = bench_lengths[:args.max_rows_per_bench]
            lengths.extend(bench_lengths)
        if len(lengths) > int(d["row"].max()):
            lengths = np.asarray(lengths, dtype=np.float64)
            rel = d["pos"].astype(np.float64) / np.maximum(
                lengths[d["row"].astype(int)], 1.0)

    quads = quadrant_masks(hs, ht)
    target = quads[args.target_quadrant] & (rb > args.target_rkl)
    dist = target_distance(args.target_quadrant, hs, ht)

    out = {
        "model": args.model_name,
        "base": args.base_name,
        "n_positions": int(n),
        "benches": benches,
        "target_quadrant": args.target_quadrant,
        "target_rkl": args.target_rkl,
        "overall": stats(np.ones(n, bool), rb, ra, fb, fa),
        "per_bench_overall": {},
        "target": stats(target, rb, ra, fb, fa),
        "non_target": stats(~target, rb, ra, fb, fa),
        "per_bench_target": {},
        "quadrants": {},
        "quadrants_rkl_gt": {},
        "distance_bins": {},
        "rkl_bins": {},
        "rel_pos_bins": {},
        "top1": {},
    }

    for i, b in enumerate(benches):
        bm = bid == i
        out["per_bench_overall"][b] = stats(bm, rb, ra, fb, fa)
        out["per_bench_target"][b] = {
            "target": stats(bm & target, rb, ra, fb, fa),
            "non_target": stats(bm & ~target, rb, ra, fb, fa),
        }

    for name, m in quads.items():
        out["quadrants"][name] = stats(m, rb, ra, fb, fa)
        out["quadrants_rkl_gt"][name] = stats(
            m & (rb > args.target_rkl), rb, ra, fb, fa)

    dist_bins = [
        ("d=0", dist == 0),
        ("0<d≤0.25", (dist > 0) & (dist <= 0.25)),
        ("0.25<d≤0.5", (dist > 0.25) & (dist <= 0.5)),
        ("0.5<d≤1", (dist > 0.5) & (dist <= 1.0)),
        ("d>1", dist > 1.0),
    ]
    for name, m in dist_bins:
        out["distance_bins"][name] = stats(m & (rb > args.target_rkl),
                                           rb, ra, fb, fa)

    edges = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, np.inf]
    labels = ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5",
              "0.5-1", "1-2", ">2"]
    total_rd = float((rb - ra).sum())
    total_fd = float((fb - fa).sum())
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        m = (rb >= lo) & (rb < hi)
        s = stats(m, rb, ra, fb, fa)
        if s["n"]:
            s["rkl_share_of_total_drop"] = (s["rkl_abs_drop"] / total_rd
                                            if total_rd != 0 else None)
            s["fkl_share_of_total_drop"] = (s["fkl_abs_drop"] / total_fd
                                            if total_fd != 0 else None)
        out["rkl_bins"][lab] = s

    if rel is not None:
        for k in range(10):
            m = (rel >= k / 10.0) & (rel < (k + 1) / 10.0 if k < 9
                                     else rel <= 1.0)
            out["rel_pos_bins"][f"{k*10}-{(k+1)*10}%"] = stats(
                m, rb, ra, fb, fa)

    out["top1"]["match"] = stats(match, rb, ra, fb, fa)
    out["top1"]["mismatch"] = stats(~match, rb, ra, fb, fa)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    L = [
        "# 教师轨迹逐位置 KL：整体与局部（" + args.model_name + " vs base）",
        "",
        f"- 位置数：{n:,}；benchmarks：{', '.join(benches)}",
        f"- 训练区域代理：full-vocab {args.target_quadrant} "
        f"（H_S/H_T 阈值 1）+ base RKL>{args.target_rkl:g}；",
        "  训练 mask 用的是 top-60 union 熵，这里是 full-vocab 熵，口径略有差异。",
        "- 表中 RKL/FKL 降幅为正表示比 base 更接近教师；改善/恶化是逐位置比例。",
        "",
        "## 1. 整体",
        "",
        "| bench | n | RKL base → arm | RKL 降幅 | RKL 改善/恶化 | "
        "FKL base → arm | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row_md("全部", out["overall"]),
    ]
    for b in benches:
        L.append(row_md(b, out["per_bench_overall"][b]))

    L += [
        "",
        "## 2. 训练区域代理 vs 其余",
        "",
        "| 分组 | n | RKL base → arm | RKL 降幅 | RKL 改善/恶化 | "
        "FKL base → arm | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row_md("目标区域", out["target"]),
        row_md("非目标", out["non_target"]),
    ]
    for b in benches:
        t = out["per_bench_target"][b]
        L.append(row_md(f"{b} · 目标", t["target"]))
        L.append(row_md(f"{b} · 非目标", t["non_target"]))

    L += [
        "",
        "## 3. full-vocab 熵象限",
        "",
        "| 象限 | n | RKL base → arm | RKL 降幅 | RKL 改善/恶化 | "
        "FKL base → arm | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q in ["HH", "HL", "LH", "LL"]:
        L.append(row_md(q, out["quadrants"][q]))

    L += [
        "",
        "## 4. 到目标象限的熵距离（base RKL>阈值内）",
        "",
        "| 距离 | n | RKL 降幅 | RKL 改善/恶化 | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in out["distance_bins"].items():
        if s["n"]:
            L.append(f"| {name} | {s['n']:,} | {pct(s['rkl_red'])} | "
                     f"{100*s['rkl_imp']:.1f}% / {100*s['rkl_wor']:.1f}% | "
                     f"{pct(s['fkl_red'])} | "
                     f"{100*s['fkl_imp']:.1f}% / {100*s['fkl_wor']:.1f}% |")

    L += [
        "",
        "## 5. base RKL 分档（绝对变化 + 对总降幅的贡献）",
        "",
        "低 base-RKL 档的相对百分比不稳定，这里同时给每位置绝对变化",
        "（负值=更接近教师）和该档对总变化的贡献。",
        "",
        "| base RKL | n | RKL base → arm | ΔRKL/位置 | RKL 贡献 | "
        "FKL base → arm | ΔFKL/位置 | FKL 贡献 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lab, s in out["rkl_bins"].items():
        if s["n"]:
            rs = s.get("rkl_share_of_total_drop")
            fs = s.get("fkl_share_of_total_drop")
            L.append(
                f"| {lab} | {s['n']:,} | "
                f"{s['rkl_base']:.4f} → {s['rkl_arm']:.4f} | "
                f"{s['rkl_arm'] - s['rkl_base']:+.5f} | "
                f"{'n/a' if rs is None else f'{100*rs:+.1f}%'} | "
                f"{s['fkl_base']:.4f} → {s['fkl_arm']:.4f} | "
                f"{s['fkl_arm'] - s['fkl_base']:+.5f} | "
                f"{'n/a' if fs is None else f'{100*fs:+.1f}%'} |")

    if rel is not None:
        L += [
            "",
            "## 6. 响应内相对位置（十分位）",
            "",
            "| 位置 | n | RKL 降幅 | RKL 改善/恶化 | FKL 降幅 | FKL 改善/恶化 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for lab, s in out["rel_pos_bins"].items():
            if s["n"]:
                L.append(f"| {lab} | {s['n']:,} | {pct(s['rkl_red'])} | "
                         f"{100*s['rkl_imp']:.1f}% / {100*s['rkl_wor']:.1f}% | "
                         f"{pct(s['fkl_red'])} | "
                         f"{100*s['fkl_imp']:.1f}% / {100*s['fkl_wor']:.1f}% |")

    L += [
        "",
        "## 7. base top1 一致 / 不一致",
        "",
        "| 分组 | n | RKL 降幅 | RKL 改善/恶化 | FKL 降幅 | FKL 改善/恶化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in out["top1"].items():
        if s["n"]:
            L.append(f"| {name} | {s['n']:,} | {pct(s['rkl_red'])} | "
                     f"{100*s['rkl_imp']:.1f}% / {100*s['rkl_wor']:.1f}% | "
                     f"{pct(s['fkl_red'])} | "
                     f"{100*s['fkl_imp']:.1f}% / {100*s['fkl_wor']:.1f}% |")

    L += [
        "",
        "## 读法",
        "",
        "- 整体降幅看第 1 节；若 RKL/FKL 都为正，说明训练后的 hh_rkl 在教师轨迹上",
        "  整体更接近教师，而不只是在自己训练的 mask 上。",
        "- 局部看第 2/3/4 节：目标区域降幅明显大于非目标，说明效果集中在训练分布附近；",
        "  第 5 节看是否只是高 base-KL 位置在驱动；第 6 节看是否集中在回答的前/中/后段。",
        "- full-vocab 熵与训练 top-60 union 熵不完全一致，分组只作近似；",
        "  对边界附近的结论要留余地。",
        "",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nsaved {out_dir}/REPORT_zh.md and summary.json")


if __name__ == "__main__":
    main()
