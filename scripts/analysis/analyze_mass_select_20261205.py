#!/usr/bin/env python
"""Dedicated analysis for the mass-select 2x2 experiment (2026-12-05).

Arms: mass_hi_{rkl,fkl} trained on heavy-conflict positions (mass_hi_760),
mass_lo_{rkl,fkl} on near-zero-mass positions (mass_lo_760, stratum-matched).

Readouts:
  pool   (training texts, 86,803 positions — hi/lo flags live here)
    1. Direction pairs, same positions: HI-FKL vs HI-RKL on hi positions,
       LO-FKL vs LO-RKL on lo positions.
    2. Quality contrasts, same eval positions / different training sets:
       hi_X arm vs lo_X arm on hi / lo / all positions (X = fkl, rkl).
    3. Overall per-arm deltas; per-quadrant breakdown.
  heldout (64 replacement trajectories, different texts) and
  teacher (aime24/25 + amc23 teacher rollouts):
    overall per-arm deltas + deltas by the eval grid's own entropy quadrant
    (hs_base/ht_base) — hi/lo membership does not transfer across texts.

Deltas are base - arm (positive = closer to teacher) on total=rkl+fkl and
on rkl/fkl separately.  Uncertainty: cluster bootstrap over trajectories
(2000 resamples) + per-trajectory-sign permutation p-values.

Smoke-tested against the joint4 merged evals via key renaming (2026-12-05).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = {
    "hi_fkl": "mass_hi_fkl", "hi_rkl": "mass_hi_rkl",
    "lo_fkl": "mass_lo_fkl", "lo_rkl": "mass_lo_rkl",
}
METRICS = ("total", "rkl", "fkl")


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def deltas(z, arm):
    dt = (z["rkl_base"] + z["fkl_base"]) - (z[f"rkl_{arm}"] + z[f"fkl_{arm}"])
    return {"total": dt,
            "rkl": z["rkl_base"] - z[f"rkl_{arm}"],
            "fkl": z["fkl_base"] - z[f"fkl_{arm}"]}


def boot_diff(x, y, traj, n_boot=2000, seed=0):
    """Cluster bootstrap CI + per-trajectory-sign permutation p for mean(x-y)."""
    rng = np.random.default_rng(seed)
    d = x - y
    tids = np.unique(traj)
    sums = np.array([d[traj == t].sum() for t in tids])
    cnts = np.array([(traj == t).sum() for t in tids])
    idx = rng.integers(0, len(tids), size=(n_boot, len(tids)))
    means = (sums[idx] / cnts[idx]).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(tids)))
    perm = (signs * sums).sum(axis=1) / cnts.sum()
    return {"mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_perm": float((np.abs(perm) >= abs(d.mean())).mean()),
            "n_pos": int(len(d))}


def quadrant_of(hs, ht):
    return np.where(hs > 1, np.where(ht > 1, "HH", "HL"),
                    np.where(ht > 1, "LH", "LL"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/mass_select_20261205")
    ap.add_argument("--positions",
                    default="tasks/mass_select_20261205/positions.npz")
    ap.add_argument("--hi-flag", default="mass_hi_760")
    ap.add_argument("--lo-flag", default="mass_lo_760")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out_dir or root / "mass_analysis")
    out.mkdir(parents=True, exist_ok=True)

    P = load_npz(args.positions)
    hi = P[args.hi_flag].astype(bool)
    lo = P[args.lo_flag].astype(bool)
    quad_pool = quadrant_of(P["hs"], P["ht"])

    rows, pair_rows = [], []

    # ---------------- pool: full analysis ----------------
    f = root / "eval/pool_position_kl.npz"
    if f.exists():
        z = load_npz(f)
        traj = z["traj"]
        D = {k: deltas(z, v) for k, v in ARMS.items()}
        for k in ARMS:
            rows.append({"set": "pool", "comparison": "overall",
                         "spec": k, "metric": "total",
                         "mean": float(D[k]["total"].mean()),
                         "mean_rkl": float(D[k]["rkl"].mean()),
                         "mean_fkl": float(D[k]["fkl"].mean()),
                         "n_pos": len(traj)})

        for grp, mask, a, b in (("HI", hi, "hi_fkl", "hi_rkl"),
                                ("LO", lo, "lo_fkl", "lo_rkl")):
            for met in METRICS:
                st = boot_diff(D[a][met][mask], D[b][met][mask],
                               traj[mask], args.n_boot)
                pair_rows.append({"set": "pool", "pair": f"{grp}-fkl-vs-rkl",
                                  "metric": met, "region": grp, **st})

        for met in METRICS:
            for region, rmask in (("hi", hi), ("lo", lo),
                                  ("all", np.ones(len(traj), bool))):
                for loss in ("fkl", "rkl"):
                    st = boot_diff(D[f"hi_{loss}"][met][rmask],
                                   D[f"lo_{loss}"][met][rmask],
                                   traj[rmask], args.n_boot)
                    rows.append({"set": "pool",
                                 "comparison": "hi_trained_vs_lo_trained",
                                 "spec": f"{loss}_on_{region}",
                                 "metric": met, **st})

        # per-quadrant breakdown of total delta, per arm
        for k in ARMS:
            for q in ("HH", "HL", "LH", "LL"):
                m = quad_pool == q
                rows.append({"set": "pool", "comparison": "by_quadrant",
                             "spec": f"{k}@{q}", "metric": "total",
                             "mean": float(D[k]["total"][m].mean()),
                             "n_pos": int(m.sum())})
    else:
        print(f"[warn] missing {f}")

    # ---------------- heldout / teacher: transfer readouts ----------------
    for set_name, rel in (("heldout", "eval/holdout_position_kl.npz"),
                          ("teacher", "eval/teacher_position_kl.npz")):
        f = root / rel
        if not f.exists():
            print(f"[warn] missing {f}")
            continue
        z = load_npz(f)
        traj = z["traj"] if "traj" in z else z["row"]
        D = {k: deltas(z, v) for k, v in ARMS.items()}
        for k in ARMS:
            rows.append({"set": set_name, "comparison": "overall",
                         "spec": k, "metric": "total",
                         "mean": float(D[k]["total"].mean()),
                         "mean_rkl": float(D[k]["rkl"].mean()),
                         "mean_fkl": float(D[k]["fkl"].mean()),
                         "n_pos": len(traj)})
        if "hs_base" in z:
            q = quadrant_of(z["hs_base"], z["ht_base"])
            for k in ARMS:
                for qq in ("HH", "HL", "LH", "LL"):
                    m = q == qq
                    if m.sum():
                        rows.append({"set": set_name,
                                     "comparison": "by_quadrant",
                                     "spec": f"{k}@{qq}", "metric": "total",
                                     "mean": float(D[k]["total"][m].mean()),
                                     "n_pos": int(m.sum())})
        # cross-arm contrasts on the same eval rows (cluster bootstrap)
        for loss in ("fkl", "rkl"):
            st = boot_diff(D[f"hi_{loss}"]["total"], D[f"lo_{loss}"]["total"],
                           traj, args.n_boot)
            rows.append({"set": set_name,
                         "comparison": "hi_trained_vs_lo_trained",
                         "spec": f"{loss}_on_all", "metric": "total", **st})

    # ---------------- outputs ----------------
    def write_csv(fname, rows_):
        if not rows_:
            return
        keys = sorted({k for r in rows_ for k in r})
        with open(out / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_)

    write_csv("overall_and_quality.csv", rows)
    write_csv("direction_pairs.csv", pair_rows)

    L = ["# mass 选位实验分析", "",
         "Δ = base − arm（正 = 更接近老师）；total = rkl+fkl。", ""]
    for set_name in ("pool", "heldout", "teacher"):
        sub = [r for r in rows if r["set"] == set_name
               and r["comparison"] == "overall"]
        if sub:
            L.append(f"## {set_name} 总体（Δtotal）")
            L.append("")
            L.append("| arm | Δtotal | Δrkl | Δfkl | n |")
            L.append("|---|---|---|---|---|")
            for r in sub:
                L.append(f"| {r['spec']} | {r['mean']:+.4f} | "
                         f"{r.get('mean_rkl', float('nan')):+.4f} | "
                         f"{r.get('mean_fkl', float('nan')):+.4f} | "
                         f"{r['n_pos']} |")
            L.append("")
    if pair_rows:
        L.append("## 方向配对（同位置 FKL−RKL）")
        L.append("")
        L.append("| pair | metric | mean | 95% CI | p_perm | n |")
        L.append("|---|---|---|---|---|---|")
        for r in pair_rows:
            L.append(f"| {r['pair']} | {r['metric']} | {r['mean']:+.4f} | "
                     f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] | "
                     f"{r['p_perm']:.3f} | {r['n_pos']} |")
        L.append("")
    q = [r for r in rows if r["comparison"] == "hi_trained_vs_lo_trained"]
    if q:
        L.append("## 质量对比（hi 训练臂 − lo 训练臂，同评测位置）")
        L.append("")
        L.append("| set | spec | metric | mean | 95% CI | p_perm | n |")
        L.append("|---|---|---|---|---|---|---|")
        for r in q:
            L.append(f"| {r['set']} | {r['spec']} | {r['metric']} | "
                     f"{r['mean']:+.4f} | [{r['ci_lo']:+.4f},"
                     f"{r['ci_hi']:+.4f}] | {r['p_perm']:.3f} | "
                     f"{r['n_pos']} |")
        L.append("")
    (out / "REPORT_zh.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(
        {"args": vars(args), "n_rows": len(rows),
         "n_pair_rows": len(pair_rows)}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
