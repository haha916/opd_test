#!/usr/bin/env python
"""Dedicated analysis for the zero-conflict 2-arm experiment (2026-12-06).

Arms: zeroconf_{rkl,fkl} trained on strict zero-conflict positions
(n_conflict==0, flag zeroconf_760, 520 positions).

Readouts:
  A. Within task (root = outputs/zeroconf_20261206)
     1. Direction pair ZC-FKL vs ZC-RKL on the zeroconf_760 positions
        (pool) -- the headline number; benchmark: HI +0.81 / LO +0.30.
     2. Overall per-arm deltas on pool / heldout / teacher.
     3. Per-quadrant breakdown (pool).
  B. Cross-task (join outputs/mass_select_20261205/eval on traj/pos)
     1. Combined direction pairs: HI / LO / ZC on their own positions.
     2. Cross-arm contrasts on the same eval rows: zc_X vs lo_X and
        zc_X vs hi_X on all pool / heldout / teacher positions
        (X = fkl, rkl; disjoint training sets by construction).

Deltas are base - arm (positive = closer to teacher).  Uncertainty:
cluster bootstrap over trajectories (2000 resamples) + per-trajectory
sign permutation p-values.  CPU-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = {"zc_fkl": "zeroconf_fkl", "zc_rkl": "zeroconf_rkl"}
MASS_ARMS = {"hi_fkl": "mass_hi_fkl", "hi_rkl": "mass_hi_rkl",
             "lo_fkl": "mass_lo_fkl", "lo_rkl": "mass_lo_rkl"}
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


def align(z_other, traj, pos):
    """Row-index map from zeroconf eval rows into mass eval rows by (traj,pos)."""
    idx_of = {(int(t), int(p)): i for i, (t, p)
              in enumerate(zip(z_other["traj"], z_other["pos"]))}
    return np.array([idx_of[(int(t), int(p))]
                     for t, p in zip(traj, pos)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/zeroconf_20261206")
    ap.add_argument("--positions",
                    default="tasks/zeroconf_20261206/positions.npz")
    ap.add_argument("--zc-flag", default="zeroconf_760")
    ap.add_argument("--mass-root", default="outputs/mass_select_20261205")
    ap.add_argument("--mass-positions",
                    default="tasks/mass_select_20261205/positions.npz")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out_dir or root / "zeroconf_analysis")
    out.mkdir(parents=True, exist_ok=True)

    P = load_npz(args.positions)
    zc = P[args.zc_flag].astype(bool)
    quad_pool = quadrant_of(P["hs"], P["ht"])
    MP = load_npz(args.mass_positions)
    hi = MP["mass_hi_760"].astype(bool)
    lo = MP["mass_lo_760"].astype(bool)

    rows, pair_rows, cross_rows = [], [], []

    # ---------------- A. within task ----------------
    fz = root / "eval/pool_position_kl.npz"
    mz = Path(args.mass_root) / "eval/pool_position_kl.npz"
    zmap = None
    if fz.exists():
        z = load_npz(fz)
        traj = z["traj"]
        D = {k: deltas(z, v) for k, v in ARMS.items()}
        for k in ARMS:
            rows.append({"set": "pool", "comparison": "overall",
                         "spec": k, "metric": "total",
                         "mean": float(D[k]["total"].mean()),
                         "mean_rkl": float(D[k]["rkl"].mean()),
                         "mean_fkl": float(D[k]["fkl"].mean()),
                         "n_pos": len(traj)})
        for met in METRICS:
            st = boot_diff(D["zc_fkl"][met][zc], D["zc_rkl"][met][zc],
                           traj[zc], args.n_boot)
            pair_rows.append({"set": "pool", "pair": "ZC-fkl-vs-rkl",
                              "metric": met, "region": "ZC", **st})
        for k in ARMS:
            for q in ("HH", "HL", "LH", "LL"):
                m = quad_pool == q
                rows.append({"set": "pool", "comparison": "by_quadrant",
                             "spec": f"{k}@{q}", "metric": "total",
                             "mean": float(D[k]["total"][m].mean()),
                             "n_pos": int(m.sum())})
        # base level of the training set, for context
        rows.append({"set": "pool", "comparison": "base_level",
                     "spec": "zc760", "metric": "total",
                     "mean": float((z["rkl_base"][zc]
                                    + z["fkl_base"][zc]).mean()),
                     "n_pos": int(zc.sum())})

        # ---- B. cross-task on pool ----
        if mz.exists():
            m = load_npz(mz)
            same = (len(m["traj"]) == len(traj)
                    and np.array_equal(m["traj"], traj)
                    and np.array_equal(m["pos"], z["pos"]))
            zmap = np.arange(len(traj)) if same else align(m, traj, z["pos"])
            print(f"pool cross-task join: "
                  f"{'row-order identical' if same else 'key-aligned'}")
            DM = {k: deltas(m, v) for k, v in MASS_ARMS.items()}
            # combined direction pairs on own positions
            for name, mask, da, db in (
                    ("HI", hi, DM["hi_fkl"], DM["hi_rkl"]),
                    ("LO", lo, DM["lo_fkl"], DM["lo_rkl"]),
                    ("ZC", zc, D["zc_fkl"], D["zc_rkl"])):
                for met in METRICS:
                    st = boot_diff(da[met][mask], db[met][mask],
                                   traj[mask], args.n_boot)
                    pair_rows.append({"set": "pool", "pair": f"{name}-fkl-vs-rkl",
                                      "metric": met, "region": name, **st})
            # cross-arm contrasts: zc_X vs lo_X, zc_X vs hi_X, same rows
            for loss in ("fkl", "rkl"):
                for other, ref in (("lo", f"lo_{loss}"), ("hi", f"hi_{loss}")):
                    for met in METRICS:
                        st = boot_diff(D[f"zc_{loss}"][met],
                                       DM[ref][met][zmap],
                                       traj, args.n_boot)
                        cross_rows.append({"set": "pool",
                                           "comparison": f"zc_vs_{other}",
                                           "spec": f"{loss}_on_all",
                                           "metric": met, **st})
        else:
            print(f"[warn] missing {mz}")
    else:
        print(f"[warn] missing {fz}")

    # ---------------- heldout / teacher ----------------
    for set_name, rel in (("heldout", "eval/holdout_position_kl.npz"),
                          ("teacher", "eval/teacher_position_kl.npz")):
        f = root / rel
        mf = Path(args.mass_root) / rel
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
        if mf.exists():
            m = load_npz(mf)
            mtraj = m["traj"] if "traj" in m else m["row"]
            same = (len(mtraj) == len(traj) and np.array_equal(mtraj, traj)
                    and np.array_equal(m["pos"] if "pos" in m else traj,
                                       z["pos"] if "pos" in z else traj))
            zmap = (np.arange(len(traj)) if same
                    else align(m, traj, z["pos"] if "pos" in z else traj))
            DM = {k: deltas(m, v) for k, v in MASS_ARMS.items()}
            for loss in ("fkl", "rkl"):
                for other, ref in (("lo", f"lo_{loss}"), ("hi", f"hi_{loss}")):
                    st = boot_diff(D[f"zc_{loss}"]["total"],
                                   DM[ref]["total"][zmap],
                                   traj, args.n_boot)
                    cross_rows.append({"set": set_name,
                                       "comparison": f"zc_vs_{other}",
                                       "spec": f"{loss}_on_all",
                                       "metric": "total", **st})
            # ZC internal pair is not defined off-pool; record arm split
            for met in METRICS:
                st = boot_diff(D["zc_fkl"][met], D["zc_rkl"][met],
                               traj, args.n_boot)
                pair_rows.append({"set": set_name, "pair": "ZC-fkl-vs-rkl",
                                  "metric": met, "region": "ALL", **st})
        else:
            print(f"[warn] missing {mf}")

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
    write_csv("cross_contrasts.csv", cross_rows)

    L = ["# zeroconf 两臂实验分析", "",
         "Δ = base − arm（正 = 更接近老师）；total = rkl+fkl。"
         "基准：HI 配对 +0.811 / LO 配对 +0.306（12-05）。", ""]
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
        L.append("## 方向配对（FKL−RKL）")
        L.append("")
        L.append("| set | pair | metric | mean | 95% CI | p_perm | n |")
        L.append("|---|---|---|---|---|---|---|")
        for r in pair_rows:
            L.append(f"| {r['set']} | {r['pair']} | {r['metric']} | "
                     f"{r['mean']:+.4f} | [{r['ci_lo']:+.4f},"
                     f"{r['ci_hi']:+.4f}] | {r['p_perm']:.3f} | "
                     f"{r['n_pos']} |")
        L.append("")
    if cross_rows:
        L.append("## 跨组对比（zc 训练臂 − hi/lo 训练臂，同评测位置）")
        L.append("")
        L.append("| set | comparison | spec | metric | mean | 95% CI "
                 "| p_perm | n |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in cross_rows:
            L.append(f"| {r['set']} | {r['comparison']} | {r['spec']} | "
                     f"{r['metric']} | {r['mean']:+.4f} | "
                     f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] | "
                     f"{r['p_perm']:.3f} | {r['n_pos']} |")
        L.append("")
    (out / "REPORT_zh.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(
        {"args": vars(args), "n_rows": len(rows),
         "n_pair_rows": len(pair_rows), "n_cross_rows": len(cross_rows)},
        indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
