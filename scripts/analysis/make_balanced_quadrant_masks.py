#!/usr/bin/env python
"""Build balanced 4-quadrant masks for the fixed-pool OPD experiment.

The original 4x2 design (4 entropy quadrants x {RKL, FKL}) has very
different quadrant sizes and KL magnitudes.  This script selects a fixed
number of positions per quadrant, matched either on the loss-specific KL
(RKL for RKL arms, FKL for FKL arms) or jointly on (RKL, FKL).

Outputs a positions NPZ compatible with
``scripts/analysis/train_fixed_pool_position_mask_loss.py``:

  --positions-npz outputs/balanced_quadrants_20261128/positions.npz \
  --flag bal_rkl_match_HH --loss rkl ...

Flags written:
  bal_rkl_match_{HH,HL,LH,LL}   loss-specific RKL matching, n=--n
  bal_fkl_match_{HH,HL,LH,LL}   loss-specific FKL matching, n=--n
  bal_joint3_{HH,HL,LH,LL}      joint (RKL,FKL) 3x3 quantile matching
  bal_joint4_{HH,HL,LH,LL}      joint (RKL,FKL) 4x4 quantile matching

The original quadrant masks are also included as ``orig_{HH,HL,LH,LL}``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SHAPE = REPO / "outputs/shape_arms_20261116/positions.npz"
POOL = REPO / "outputs/highbb_full_vs_partial_20261127/eval/pool_position_kl.npz"


def bin_edges(vals, n_bins, mode):
    if mode == "quantile":
        e = np.quantile(vals, np.linspace(0, 1, n_bins + 1))
    else:  # equal-width in log10
        lo, hi = np.quantile(vals, [0.0, 1.0])
        e = np.linspace(lo, hi, n_bins + 1)
    e[0] -= 1e-9
    e[-1] += 1e-9
    return e


def select_1d(vals, lv, edges, quads, n, rng):
    counts = {k: np.histogram(lv[quads[k]], bins=edges)[0] for k in quads}
    mins = np.minimum.reduce([counts[k] for k in quads])
    if mins.sum() < n:
        raise SystemExit(f"not enough common support: max N={int(mins.sum())}")
    alloc = np.floor(mins / mins.sum() * n).astype(int)
    rem = n - int(alloc.sum())
    if rem > 0:
        order = np.argsort(-(mins / mins.sum() * n - alloc))
        alloc[order[:rem]] += 1
    sel = {k: np.zeros(len(vals), bool) for k in quads}
    for i in range(len(edges) - 1):
        m = int(alloc[i])
        if m <= 0:
            continue
        for k in quads:
            idx = np.where(quads[k] & (lv >= edges[i]) & (lv < edges[i + 1]))[0]
            if len(idx) < m:
                raise SystemExit(f"bin {i} quadrant {k}: {len(idx)} < {m}")
            sel[k][rng.choice(idx, size=m, replace=False)] = True
    return sel, alloc, mins


def select_2d(lr, lf, quads, nb, rng):
    active = np.zeros(len(lr), bool)
    for m in quads.values():
        active |= m
    er = bin_edges(lr[active], nb, "quantile")
    ef = bin_edges(lf[active], nb, "quantile")
    counts = {k: np.histogram2d(lr[quads[k]], lf[quads[k]], bins=[er, ef])[0]
              for k in quads}
    mins = np.minimum.reduce([counts[k] for k in quads])
    sel = {k: np.zeros(len(lr), bool) for k in quads}
    for i in range(nb):
        for j in range(nb):
            m = int(mins[i, j])
            if m <= 0:
                continue
            for k in quads:
                idx = np.where(quads[k] & (lr >= er[i]) & (lr < er[i + 1])
                               & (lf >= ef[j]) & (lf < ef[j + 1]))[0]
                if len(idx) < m:
                    raise SystemExit(f"cell {i},{j} quadrant {k}: {len(idx)} < {m}")
                sel[k][rng.choice(idx, size=m, replace=False)] = True
    return sel, int(mins.sum())


def smd(vals, quads, sel):
    allv = np.concatenate([vals[sel[k]] for k in quads])
    mu, sd = allv.mean(), allv.std()
    return max(abs(vals[sel[k]].mean() - mu) / sd for k in quads) if sd > 0 else 0.0


def summarize(name, sel, quads, r, f, hs, ht, traj):
    rec = {"design": name, "quadrants": {}}
    for k in quads:
        m = sel[k]
        t = traj[m]
        rec["quadrants"][k] = {
            "n": int(m.sum()),
            "rkl_mean": float(r[m].mean()),
            "rkl_median": float(np.median(r[m])),
            "fkl_mean": float(f[m].mean()),
            "fkl_median": float(np.median(f[m])),
            "total_mean": float((r + f)[m].mean()),
            "hs_mean": float(hs[m].mean()),
            "ht_mean": float(ht[m].mean()),
            "n_trajectories": int(len(np.unique(t))),
        }
    rec["smd"] = {
        "rkl": smd(r, quads, sel),
        "fkl": smd(f, quads, sel),
        "total": smd(r + f, quads, sel),
    }
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO / "outputs/balanced_quadrants_20261128"))
    ap.add_argument("--n", type=int, default=1400,
                    help="positions per quadrant for the loss-specific designs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    s = np.load(SHAPE)
    p = np.load(POOL)
    hs = s["hs"].astype(np.float64)
    ht = s["ht"].astype(np.float64)
    r1 = s["rkl1"].astype(np.float64)
    traj = s["traj"].astype(np.int32)
    pos = s["pos"].astype(np.int32)
    r = p["rkl_base"].astype(np.float64)
    f = p["fkl_base"].astype(np.float64)
    assert np.array_equal(s["traj"], p["traj"]) and np.array_equal(s["pos"], p["pos"])

    quads = {
        "HH": (hs > 1) & (ht > 1) & (r1 > 0.2),
        "HL": (hs > 1) & (ht < 1) & (r1 > 0.2),
        "LH": (hs < 1) & (ht > 1) & (r1 > 0.2),
        "LL": (hs < 1) & (ht < 1) & (r1 > 0.2),
    }
    lr = np.log10(np.maximum(r, 1e-6))
    lf = np.log10(np.maximum(f, 1e-6))
    rng = np.random.default_rng(args.seed)

    flags = {}
    for k, m in quads.items():
        flags[f"orig_{k}"] = m

    summary = {"seed": args.seed, "n_positions": int(len(r)),
               "quadrant_sizes": {k: int(v.sum()) for k, v in quads.items()},
               "designs": {}}

    # Loss-specific: RKL-matched.
    # Fixed equal-width log bins; this gave the best RKL balance in the
    # design search (SMD ~0.04 at n=1400).
    er = np.array([-1.0, 0.0, 0.5, 1.0, 1.5])
    selR, allocR, minsR = select_1d(r, lr, er, quads, args.n, rng)
    for k in quads:
        flags[f"bal_rkl_match_{k}"] = selR[k]
    summary["designs"]["rkl_match"] = summarize(
        "rkl_match", selR, quads, r, f, hs, ht, traj)
    summary["designs"]["rkl_match"]["bin_edges_log10"] = er.tolist()
    summary["designs"]["rkl_match"]["bin_ranges"] = [
        [float(10 ** er[i]), float(10 ** er[i + 1])] for i in range(len(er) - 1)]
    summary["designs"]["rkl_match"]["alloc_per_quadrant"] = allocR.tolist()

    # Loss-specific: FKL-matched.
    active = np.zeros(len(r), bool)
    for m in quads.values():
        active |= m
    ef = bin_edges(lf[active], 10, "quantile")
    selF, allocF, minsF = select_1d(f, lf, ef, quads, args.n, rng)
    for k in quads:
        flags[f"bal_fkl_match_{k}"] = selF[k]
    summary["designs"]["fkl_match"] = summarize(
        "fkl_match", selF, quads, r, f, hs, ht, traj)
    summary["designs"]["fkl_match"]["bin_edges_log10"] = ef.tolist()
    summary["designs"]["fkl_match"]["bin_ranges"] = [
        [float(10 ** ef[i]), float(10 ** ef[i + 1])] for i in range(len(ef) - 1)]
    summary["designs"]["fkl_match"]["alloc_per_quadrant"] = allocF.tolist()

    # Joint (paired) designs.
    for nb in (3, 4):
        selJ, nJ = select_2d(lr, lf, quads, nb, rng)
        for k in quads:
            flags[f"bal_joint{nb}_{k}"] = selJ[k]
        key = f"joint{nb}"
        summary["designs"][key] = summarize(
            key, selJ, quads, r, f, hs, ht, traj)
        summary["designs"][key]["n"] = nJ

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "positions.npz",
        traj=traj, pos=pos, hs=hs, ht=ht, rkl1=r1, rkl=r, fkl=f,
        **flags,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {out/'positions.npz'}")
    print(f"wrote {out/'summary.json'}")
    for name, rec in summary["designs"].items():
        print(f"\n{name}: n/quadrant~{rec['quadrants']['HH']['n']}  "
              f"SMD rkl={rec['smd']['rkl']:.3f} fkl={rec['smd']['fkl']:.3f} "
              f"total={rec['smd']['total']:.3f}")
        for k in quads:
            q = rec["quadrants"][k]
            print(f"  {k} n={q['n']} rkl={q['rkl_mean']:.3f} fkl={q['fkl_mean']:.3f} "
                  f"trajs={q['n_trajectories']}")


if __name__ == "__main__":
    main()
