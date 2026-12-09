#!/usr/bin/env python
"""Quadrant-stratified impact of the bal_quad arms on the bench held-out set.

Groups every held-out position by the BASE entropy quadrant
(H_S<base vs H_T<teacher, full-vocab, threshold 1.0) and reports, per arm:

  n            positions in the cell
  dRKL/dFKL    arm - base (negative = closer to teacher = improvement),
               plus % reduction vs base
  dHS          arm student entropy - base student entropy

Writes a markdown table.

Example:
  python -I scripts/analysis/analyze_holdout_bench_quadrants.py \
    --positions outputs/heldout_bench_20261209/eval/positions.npz \
    --out outputs/heldout_bench_20261209/QUADRANTS_zh.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

QUADS = ("HH", "HL", "LH", "LL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True, nargs="+",
                    help="one or more npz files (merged by traj/pos)")
    ap.add_argument("--out", default="")
    ap.add_argument("--entropy", type=float, default=1.0)
    ap.add_argument("--min-rkl", type=float, default=0.0,
                    help="optional base-RKL floor inside each quadrant")
    ap.add_argument("--models", nargs="*", default=None,
                    help="subset of arm names (default: all non-base)")
    args = ap.parse_args()

    d: dict = {}
    for pth in args.positions:
        dd = dict(np.load(pth))
        if not d:
            d = dd
            continue
        assert np.array_equal(d["traj"], dd["traj"]) and \
            np.array_equal(d["pos"], dd["pos"]), f"traj/pos mismatch in {pth}"
        d.update({k: v for k, v in dd.items() if k not in ("traj", "pos")})
    hs_b, ht, rkl_b = d["hs_base"], d["ht"], d["rkl_base"]
    q = np.where((hs_b > args.entropy) & (ht > args.entropy), "HH",
                 np.where((hs_b > args.entropy), "HL",
                          np.where(ht > args.entropy, "LH", "LL")))
    if args.min_rkl > 0:
        q = np.where(rkl_b > args.min_rkl, q, "")

    arms = args.models or sorted(
        k[4:] for k in d if k.startswith("rkl_") and k != "rkl_base")

    lines = [
        f"# bench heldout 象限分层（H 阈值 {args.entropy}"
        + (f"，base RKL>{args.min_rkl}" if args.min_rkl > 0 else "")
        + "）",
        "",
        "每臂按 **base 熵象限**（H_S/H_T 全词表，阈值 1.0）分层。",
        "RKL̄/FKL̄ = 该象限内臂的平均 KL；ΔRKL/ΔFKL = arm − base（**负 = 更接近 teacher（改善）**）；",
        "%red = 池化降幅 1 − sum(arm)/sum(base)（正 = 改善；LL 内 base 近零位置多，"
        "勿用 per-position 比值）；H_S̄ = 臂自己的学生熵；ΔH_S = 臂 − base。",
        "",
    ]
    summary = {}
    for quad in QUADS:
        m = q == quad
        n = int(m.sum())
        lines.append(f"## 象限 {quad}（n={n}，占 {100*n/len(q):.1f}%，"
                     f"base RKL {rkl_b[m].mean():.3f} / FKL {d['fkl_base'][m].mean():.3f}"
                     f"，H_S {hs_b[m].mean():.3f} / H_T {ht[m].mean():.3f}）")
        lines.append("")
        lines.append(
            "| arm | RKL̄ | ΔRKL | RKL %red | FKL̄ | ΔFKL | FKL %red "
            "| H_S̄ | ΔH_S |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary[quad] = {"n": n}
        for arm in arms:
            r, f, h = d[f"rkl_{arm}"][m], d[f"fkl_{arm}"][m], d[f"hs_{arm}"][m]
            dr, df, dh = r - rkl_b[m], f - d["fkl_base"][m], h - hs_b[m]
            rr = (1 - r.sum() / rkl_b[m].sum()) * 100
            rf = (1 - f.sum() / d["fkl_base"][m].sum()) * 100
            summary[quad][arm] = {
                "rkl_mean": float(r.mean()), "d_rkl": float(dr.mean()),
                "rkl_red_pooled": float(rr),
                "fkl_mean": float(f.mean()), "d_fkl": float(df.mean()),
                "fkl_red_pooled": float(rf),
                "hs_mean": float(h.mean()), "d_hs": float(dh.mean()),
            }
            lines.append(
                f"| {arm} | {r.mean():.4f} | {dr.mean():+.4f} | {rr:+.1f}% "
                f"| {f.mean():.4f} | {df.mean():+.4f} | {rf:+.1f}% "
                f"| {h.mean():.4f} | {dh.mean():+.4f} |")
        lines.append(f"| base | {rkl_b[m].mean():.4f} | — | — "
                     f"| {d['fkl_base'][m].mean():.4f} | — | — "
                     f"| {hs_b[m].mean():.4f} | — |")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
