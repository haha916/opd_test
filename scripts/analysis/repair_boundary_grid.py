#!/usr/bin/env python
"""2-D boundary of RKL-vs-FKL repair speed over (pT1, pS0).

Win = RKL closes more of the teacher-top1 gap than FKL at the same position.
Prints win-rate grids and median (cR-cF) grids, plus gap-bin summaries.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEACHER = REPO / "outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"
BASE = REPO / "outputs/repair_vs_ps_20261120/base_logp/checkpoint_logp.npz"
FKL = REPO / "outputs/fkl_allpos_20261118/train/checkpoint_logp/checkpoint_logp.npz"
RKL = REPO / "outputs/allpos_rkl_T1p1_20261119/train/checkpoint_logp/checkpoint_logp.npz"
OUT = REPO / "outputs/repair_vs_ps_20261120"


def load_at(rec, t_ids):
    z = np.load(rec, allow_pickle=False)
    lp = z["s_lp200"].astype(np.float32) - z["lz_full"][:, None]
    U = z["u_ids"]
    m = U == t_ids[:, None]
    idx = m.argmax(1)
    out = np.full(len(t_ids), np.nan, np.float32)
    rows = np.where(m.any(1))[0]
    out[rows] = lp[rows, idx[rows]]
    return np.exp(out)


def cells(mask, x, y, xedges, yedges, xname, yname):
    rows = []
    for i, (x0, x1) in enumerate(zip(xedges[:-1], xedges[1:])):
        for j, (y0, y1) in enumerate(zip(yedges[:-1], yedges[1:])):
            m = mask & (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            n = int(m.sum())
            if n < 10:
                continue
            rows.append({"x": xname, "y": yname,
                         "xbin": [x0, x1], "ybin": [y0, y1], "n": n,
                         "pS0_med": float(np.median(y[m])),
                         "pT1_med": float(np.median(x[m])),
                         "cF_med": float(np.median(cF[m])),
                         "cR_med": float(np.median(cR[m])),
                         "diff_med": float(np.median(cR[m] - cF[m])),
                         "win": float((cR[m] > cF[m]).mean()),
                         "dF_med": float(np.median(dF[m])),
                         "dR_med": float(np.median(dR[m])),
                         "dwin": float((dR[m] > dF[m]).mean()),
                         "ewin": float((np.abs(pSR[m] - pT1[m])
                                        < np.abs(pSF[m] - pT1[m])).mean()),
                         "overF": float((pSF[m] > pT1[m] + 0.01).mean()),
                         "overR": float((pSR[m] > pT1[m] + 0.01).mean())})
    return rows


def main():
    global cF, cR, dF, dR, pT1, pSF, pSR
    t = np.load(TEACHER, allow_pickle=True)
    t_ids = t["ids"][:, 0].astype(np.int64)
    pT1 = np.exp(t["logp"][:, 0].astype(np.float64))
    pS0 = load_at(BASE, t_ids)
    pSF = load_at(FKL, t_ids)
    pSR = load_at(RKL, t_ids)
    g = pT1 - pS0
    dF = pSF - pS0
    dR = pSR - pS0
    cF = dF / g
    cR = dR / g
    ok = (np.isfinite(pS0) & np.isfinite(pSF) & np.isfinite(pSR)
          & (pT1 >= 0.10) & (pS0 < pT1) & (g >= 0.05))
    print(f"repaired-target positions: {int(ok.sum())}")

    pT_edges = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90,
                0.95, 1.01]
    pS_edges = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3,
                0.5, 1.01]
    rel = pS0 / pT1
    rel_edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.01]

    out = {"n": int(ok.sum())}
    out["grid_abs"] = cells(ok, pT1, pS0, pT_edges, pS_edges, "pT1", "pS0")
    out["grid_rel"] = cells(ok, pT1, rel, pT_edges, rel_edges, "pT1", "ratio")

    # gap bins overall and stratified by teacher confidence
    g_edges = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01]
    out["gap_all"] = cells(ok, np.zeros_like(g), g, [-1, 2], g_edges,
                           "all", "gap")
    out["gap_strata"] = {}
    for lo, hi in [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9),
                   (0.9, 1.01)]:
        sm = ok & (pT1 >= lo) & (pT1 < hi)
        out["gap_strata"][f"[{lo:g},{hi:g})"] = cells(
            sm, np.zeros_like(g), g, [-1, 2], g_edges, "all", "gap")

    (OUT / "boundary_grid.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    # print win-rate grid (rows pT1, cols pS0)
    def grid(rows, key, yedges, label):
        print(f"\n=== {label} ===")
        ys = [f"{a:g}-{b:g}" for a, b in zip(yedges[:-1], yedges[1:])]
        print(f"{'pT1':>10s} " + " ".join(f"{y:>9s}" for y in ys))
        for lo, hi in zip(pT_edges[:-1], pT_edges[1:]):
            vals = []
            for y0, y1 in zip(yedges[:-1], yedges[1:]):
                hit = [r for r in rows if r["xbin"] == [lo, hi]
                       and r["ybin"] == [y0, y1]]
                vals.append("    .    " if not hit
                            else f"{hit[0][key]:9.2f}")
            print(f"[{lo:4.2f},{hi:4.2f}) " + " ".join(vals))

    grid(out["grid_abs"], "win", pS_edges, "win rate cR>cF, cells (pT1 x pS0)")
    grid(out["grid_abs"], "dwin", pS_edges, "win rate dR>dF, cells (pT1 x pS0)")
    grid(out["grid_abs"], "ewin", pS_edges,
         "win rate |pSR-pT1|<|pSF-pT1|, cells (pT1 x pS0)")
    grid(out["grid_rel"], "win", rel_edges,
         "win rate cR>cF, cells (pT1 x pS0/pT1)")

    print("\n=== gap bins (all) ===")
    print(f"{'gap':>10s} {'n':>7s} {'cF':>6s} {'cR':>6s} {'win':>6s} "
          f"{'dF':>7s} {'dR':>7s} {'ewin':>6s} {'overF':>6s} {'overR':>6s}")
    for r in out["gap_all"]:
        print(f"[{r['ybin'][0]:4.2f},{r['ybin'][1]:4.2f}) {r['n']:7d} "
              f"{r['cF_med']:6.2f} {r['cR_med']:6.2f} {r['win']:6.2f} "
              f"{r['dF_med']:7.3f} {r['dR_med']:7.3f} {r['ewin']:6.2f} "
              f"{r['overF']:6.2f} {r['overR']:6.2f}")

    print("\n=== gap bins by pT1 stratum (win rate cR>cF) ===")
    print(f"{'stratum':>10s} " + " ".join(
        f"{r['ybin'][0]:g}-{r['ybin'][1]:g}" for r in out["gap_all"]))
    for k, rows in out["gap_strata"].items():
        vals = []
        for base_r in out["gap_all"]:
            hit = [r for r in rows if r["ybin"] == base_r["ybin"]]
            vals.append(f"{hit[0]['win']:.2f}" if hit else "  . ")
        print(f"{k:>10s} " + " ".join(f"{v:>7s}" for v in vals))
    print(f"\nsaved {OUT/'boundary_grid.json'}")


if __name__ == "__main__":
    main()
