#!/usr/bin/env python
"""Analyse post-training student entropy at teacher-high-entropy positions.

Inputs are produced by ``eval_entropy_at_positions.py`` for the pool (64
training trajectories), heldout repl64, and the teacher benchmark trajectories.
Each npz contains ``ht`` (teacher full-vocab entropy), ``keep = ht > 1`` and
``hs_<model>`` (student full-vocab entropy at keep positions; NaN elsewhere).

The question: does FKL training bring the student entropy closer to the
teacher entropy than RKL training at positions where the teacher is broad?

Metrics per model (on keep positions, optionally split by base student
entropy HH vs LH):

  gap      = hs_arm - ht
  |gap|    ; reduction vs base = |gap_base| - |gap_arm| (positive = closer)
  ratio    = hs_arm / ht
  frac |gap| <= 0.1 / 0.25

Paired FKL-vs-RKL comparisons use the same positions, with a cluster bootstrap
over trajectories (pool/heldout) or rows (teacher).

Example:
  python -I scripts/analysis/analyze_entropy_matching.py \
    --pool outputs/bal_joint4_20261129/entropy_matching/pool_entropy.npz \
    --heldout outputs/bal_joint4_20261129/entropy_matching/heldout_entropy.npz \
    --teacher outputs/bal_joint4_20261129/entropy_matching/teacher_entropy.npz \
    --models base hl_rkl hl_fkl lh_rkl lh_fkl benefit reverse half \
    --pairs hl_rkl:hl_fkl lh_rkl:lh_fkl benefit:reverse benefit:half \
    --out-dir outputs/bal_joint4_20261129/entropy_matching
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BOOT_B = 2000
BOOT_SEED = 0


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def boot_mean(v, cluster, b=BOOT_B, seed=BOOT_SEED):
    uniq, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=v.astype(np.float64),
                       minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(b, len(uniq)))
    means = sums[draw].sum(1) / np.maximum(cnts[draw].sum(1), 1.0)
    mean = float(sums.sum() / max(cnts.sum(), 1.0))
    lo, hi = np.quantile(means, [0.025, 0.975])
    cl_mean = sums / np.maximum(cnts, 1.0)
    return mean, float(lo), float(hi), float((cl_mean > 0).mean())


def fmt(x, nd=3):
    return f"{x:+.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="+", default=[],
                    help="a:b contrasts, e.g. hl_rkl:hl_fkl")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    datasets = {}
    for name, path in [("pool", args.pool), ("heldout", args.heldout),
                       ("teacher", args.teacher)]:
        if not path:
            continue
        ent = load_npz(path)
        keep = ent["keep"].astype(bool)
        cluster = ent.get("traj", ent.get("row"))
        datasets[name] = {"ent": ent, "keep": keep, "cluster": cluster}
        log(f"{name}: positions={len(keep)} teacher_high={int(keep.sum())}")

    has_base = "base" in args.models
    if not has_base:
        raise SystemExit("--models must include 'base'")

    # ---- per-arm entropy matching -----------------------------------------
    rows = []
    for ds_name, ds in datasets.items():
        ent, keep = ds["ent"], ds["keep"]
        ht = ent["ht"].astype(np.float64)
        hs_base = ent["hs_base"].astype(np.float64)
        masks = {
            "HT>1": keep,
            "HH": keep & (hs_base > 1),
            "LH": keep & (hs_base <= 1),
        }
        for sub, m in masks.items():
            if not m.any():
                continue
            gap_base = hs_base[m] - ht[m]
            abs_base = np.abs(gap_base)
            for model in args.models:
                hs = ent[f"hs_{model}"].astype(np.float64)[m]
                gap = hs - ht[m]
                absgap = np.abs(gap)
                rows.append({
                    "dataset": ds_name, "subset": sub, "model": model,
                    "n": int(m.sum()),
                    "mean_hs": float(hs.mean()),
                    "mean_ht": float(ht[m].mean()),
                    "mean_gap": float(gap.mean()),
                    "mean_absgap": float(absgap.mean()),
                    "mean_ratio": float((hs / ht[m]).mean()),
                    "gap_reduction_vs_base": float((abs_base - absgap).mean()),
                    "improve_frac": float((absgap < abs_base).mean()),
                    "within_0.1": float((absgap <= 0.1).mean()),
                    "within_0.25": float((absgap <= 0.25).mean()),
                })

    # ---- paired contrasts --------------------------------------------------
    contrast_rows = []
    for ds_name, ds in datasets.items():
        ent, keep = ds["ent"], ds["keep"]
        ht = ent["ht"].astype(np.float64)
        hs_base = ent["hs_base"].astype(np.float64)
        masks = {
            "HT>1": keep,
            "HH": keep & (hs_base > 1),
            "LH": keep & (hs_base <= 1),
        }
        for pair in args.pairs:
            a, b = pair.split(":")
            if a not in args.models or b not in args.models:
                continue
            for sub, m in masks.items():
                if not m.any():
                    continue
                ha = ent[f"hs_{a}"].astype(np.float64)[m]
                hb = ent[f"hs_{b}"].astype(np.float64)[m]
                ga = np.abs(ha - ht[m])
                gb = np.abs(hb - ht[m])
                d = ga - gb  # <0: a is closer to teacher entropy
                mean, lo, hi, cl_sign = boot_mean(d, ds["cluster"][m])
                contrast_rows.append({
                    "dataset": ds_name, "subset": sub,
                    "pair": f"{a}-{b}", "n": int(m.sum()),
                    "mean_absgap_diff": mean, "ci_lo": lo, "ci_hi": hi,
                    "frac_a_closer": float((d < 0).mean()),
                    "cluster_frac_a_closer": cl_sign,
                    "mean_hs_diff": float((ha - hb).mean()),
                    "mean_ht": float(ht[m].mean()),
                })

    # ---- write -------------------------------------------------------------
    def write_csv(path, data, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in data:
                w.writerow({k: r.get(k) for k in fields})

    write_csv(out / "entropy_by_arm.csv", rows,
              ["dataset", "subset", "model", "n", "mean_hs", "mean_ht",
               "mean_gap", "mean_absgap", "mean_ratio",
               "gap_reduction_vs_base", "improve_frac", "within_0.1",
               "within_0.25"])
    write_csv(out / "entropy_contrasts.csv", contrast_rows,
              ["dataset", "subset", "pair", "n", "mean_absgap_diff",
               "ci_lo", "ci_hi", "frac_a_closer", "cluster_frac_a_closer",
               "mean_hs_diff", "mean_ht"])
    summary = {"models": args.models, "pairs": args.pairs,
               "by_arm": rows, "contrasts": contrast_rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- markdown ----------------------------------------------------------
    L = []
    A = L.append
    A("# 教师高熵位置的学生熵匹配（训练后 full-vocab H_S vs H_T）")
    A("")
    A("`keep = H_T > 1`。gap = H_S(arm) − H_T；|gap| 越小越匹配。")
    A("`gap_reduction_vs_base = |gap_base| − |gap_arm|`，正值表示训练后更接近教师熵。")
    A("")
    for ds_name, ds in datasets.items():
        keep = ds["keep"]
        A(f"## {ds_name}（教师高熵位置 n={int(keep.sum())}）")
        A("")
        A("| model | H_S | H_T | gap | \\|gap\\| | 比值 | \\|gap\\| 降低 | 变近位置% | ≤0.1 | ≤0.25 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r["dataset"] != ds_name or r["subset"] != "HT>1":
                continue
            A(f"| {r['model']} | {r['mean_hs']:.3f} | {r['mean_ht']:.3f} "
              f"| {fmt(r['mean_gap'])} | {r['mean_absgap']:.3f} "
              f"| {r['mean_ratio']:.3f} | {fmt(r['gap_reduction_vs_base'])} "
              f"| {r['improve_frac']*100:.1f}% | {r['within_0.1']*100:.1f}% "
              f"| {r['within_0.25']*100:.1f}% |")
        A("")
        A("### HH / LH 拆分")
        A("")
        A("| model | subset | H_S | H_T | gap | \\|gap\\| | \\|gap\\| 降低 |")
        A("|---|---|---:|---:|---:|---:|---:|")
        for sub in ("HH", "LH"):
            for r in rows:
                if (r["dataset"] == ds_name and r["subset"] == sub):
                    A(f"| {r['model']} | {sub} | {r['mean_hs']:.3f} "
                      f"| {r['mean_ht']:.3f} | {fmt(r['mean_gap'])} "
                      f"| {r['mean_absgap']:.3f} "
                      f"| {fmt(r['gap_reduction_vs_base'])} |")
        A("")

    if contrast_rows:
        A("## 配对比较（同一位置：|gap_a| − |gap_b|，负值 = a 更接近教师熵）")
        A("")
        A("| dataset | subset | pair | n | |gap| 差 [95% CI] | a 更近位置% | 轨迹更近% | H_S 差 |")
        A("|---|---|---|---:|---|---:|---:|---:|")
        for r in contrast_rows:
            A(f"| {r['dataset']} | {r['subset']} | {r['pair']} | {r['n']} "
              f"| {fmt(r['mean_absgap_diff'])} "
              f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] "
              f"| {r['frac_a_closer']*100:.1f}% "
              f"| {r['cluster_frac_a_closer']*100:.1f}% "
              f"| {fmt(r['mean_hs_diff'])} |")
        A("")

    A("## 读法")
    A("")
    A("- 在 H_T>1 位置，若 FKL 臂的 |gap| 比 RKL 臂小，说明 FKL 把学生熵拉得更接近教师。")
    A("- HH（base H_S>1）和 LH（base H_S≤1）机制不同：HH 的 base 熵已接近教师；"
      "LH 的 base 学生过尖，是 FKL 的主要修复对象。")
    A("- 这里衡量的是 full-vocab 熵匹配，不是 KL；需与 KL 结果一起读。")
    (out / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
