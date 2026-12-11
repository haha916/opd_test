#!/usr/bin/env python
"""When is RKL repair faster than FKL, as a function of the student's
probability on the teacher's top-1 token?

Repair target: teacher top-1 token at each fixed-pool position.
  pT1 = teacher prob on its own top-1 token
  pS0 = base student prob on that token
  pSF = FKL-200 student prob on that token
  pSR = RKL-200 student prob on that token

Metrics per bin:
  dF  = pSF - pS0          (absolute repair, FKL)
  dR  = pSR - pS0          (absolute repair, RKL)
  cF  = dF / (pT1 - pS0)   (gap closure, FKL)
  cR  = dR / (pT1 - pS0)   (gap closure, RKL)

Bins are by
  * absolute pS0
  * relative pS0 / pT1
and repeated for teacher-confidence cohorts pT1 >= {0.05, 0.1, 0.5}.
Positions are restricted to pS0 < pT1 (deficit positions).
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


def p_at_teacher_top1(rec_path, t_ids):
    z = np.load(rec_path, allow_pickle=False)
    U = z["u_ids"]
    # s_lp200 stores raw logits; lz_full is the full-vocab log-normalizer.
    lp = z["s_lp200"].astype(np.float32) - z["lz_full"][:, None]
    match = U == t_ids[:, None]
    found = match.any(1)
    idx = match.argmax(1)
    out = np.full(len(t_ids), np.nan, np.float32)
    rows = np.where(found)[0]
    out[rows] = lp[rows, idx[rows]]
    return np.exp(out), found


def q(a, p):
    return float(np.nanquantile(a, p)) if len(a) else float("nan")


def summarize(name, mask, pT1, pS0, pSF, pSR):
    sel = mask & np.isfinite(pS0) & np.isfinite(pSF) & np.isfinite(pSR) & (pT1 > 0)
    n = int(sel.sum())
    if n == 0:
        return {"name": name, "n": 0}
    g = pT1[sel] - pS0[sel]
    dF = pSF[sel] - pS0[sel]
    dR = pSR[sel] - pS0[sel]
    cF = dF / g
    cR = dR / g
    return {
        "name": name, "n": n,
        "pS0_med": float(np.median(pS0[sel])),
        "pT1_med": float(np.median(pT1[sel])),
        "dF_mean": float(dF.mean()), "dR_mean": float(dR.mean()),
        "dF_med": float(np.median(dF)), "dR_med": float(np.median(dR)),
        "cF_mean": float(cF.mean()), "cR_mean": float(cR.mean()),
        "cF_med": float(np.median(cF)), "cR_med": float(np.median(cR)),
        "win_rate_R_gt_F": float((dR > dF).mean()),
        "cross50_F": float((pSF[sel] > 0.5 * pT1[sel]).mean()),
        "cross50_R": float((pSR[sel] > 0.5 * pT1[sel]).mean()),
    }


def bin_report(pT1, pS0, pSF, pSR, cohort_name, cohort_mask, edges, x, bin_name):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = cohort_mask & (x >= lo) & (x < hi)
        rows.append(summarize(f"{bin_name}[{lo:g},{hi:g})", m,
                              pT1, pS0, pSF, pSR))
    return {"cohort": cohort_name, "x": bin_name, "rows": rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = np.load(TEACHER, allow_pickle=True)
    t_ids = t["ids"][:, 0].astype(np.int64)
    pT1 = np.exp(t["logp"][:, 0].astype(np.float64))
    pS0, f0 = p_at_teacher_top1(BASE, t_ids)
    pSF, fF = p_at_teacher_top1(FKL, t_ids)
    pSR, fR = p_at_teacher_top1(RKL, t_ids)
    print(f"teacher-top1 found in union: base={f0.mean():.6f} "
          f"fkl={fF.mean():.6f} rkl={fR.mean():.6f}")

    cohorts = {
        "pT1>=0.05": pT1 >= 0.05,
        "pT1>=0.10": pT1 >= 0.10,
        "pT1>=0.50": pT1 >= 0.50,
        "pT1>=0.10,gap>=0.05": (pT1 >= 0.10) & ((pT1 - pS0) >= 0.05),
        "pT1>=0.50,gap>=0.05": (pT1 >= 0.50) & ((pT1 - pS0) >= 0.05),
    }
    abs_edges = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    rel_edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

    out = {"positions": int(len(pT1)), "cohorts": {}, "strata": {}}
    for cname, cm in cohorts.items():
        deficit = cm & (pS0 < pT1)
        rel = np.divide(pS0, pT1, out=np.full_like(pS0, np.inf), where=pT1 > 0)
        reports = {
            "absolute_pS0": bin_report(pT1, pS0, pSF, pSR, cname, deficit,
                                       abs_edges, pS0, "pS0"),
            "relative_pS0_over_pT1": bin_report(pT1, pS0, pSF, pSR, cname,
                                                deficit, rel_edges, rel,
                                                "pS0/pT1"),
        }
        out["cohorts"][cname] = reports

    # Does the crossover track absolute pS0 or pS0/pT1?  Stratify by pT1.
    strata = [(0.10, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.90),
              (0.90, 1.00)]
    rel = np.divide(pS0, pT1, out=np.full_like(pS0, np.inf), where=pT1 > 0)
    for lo, hi in strata:
        cm = (pT1 >= lo) & (pT1 < hi) & ((pT1 - pS0) >= 0.05) & (pS0 < pT1)
        key = f"pT1[{lo:g},{hi:g})"
        out["strata"][key] = {
            "n": int(cm.sum()),
            "absolute_pS0": bin_report(pT1, pS0, pSF, pSR, key, cm,
                                       abs_edges, pS0, "pS0")["rows"],
            "relative_pS0_over_pT1": bin_report(pT1, pS0, pSF, pSR, key, cm,
                                                rel_edges, rel, "pS0/pT1")["rows"],
        }

    (OUT / "repair_vs_prob.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    # compact console tables
    def show(rows):
        print(f"{'bin':18s} {'n':>7s} {'pS0_med':>8s} {'pT1_med':>8s} "
              f"{'dF_med':>8s} {'dR_med':>8s} {'cF_med':>7s} {'cR_med':>7s} "
              f"{'cF_mean':>7s} {'cR_mean':>7s} {'R>F':>6s}")
        for r in rows:
            if r["n"] == 0:
                continue
            print(f"{r['name'].split('[')[1].rstrip(')'):>18s} {r['n']:7d} "
                  f"{r['pS0_med']:8.4f} {r['pT1_med']:8.4f} "
                  f"{r['dF_med']:8.4f} {r['dR_med']:8.4f} "
                  f"{r['cF_med']:7.3f} {r['cR_med']:7.3f} "
                  f"{r['cF_mean']:7.3f} {r['cR_mean']:7.3f} "
                  f"{r['win_rate_R_gt_F']:6.2f}")

    for cname in cohorts:
        print(f"\n=== {cname} (deficit positions pS0<pT1) ===")
        for xname in ["absolute_pS0", "relative_pS0_over_pT1"]:
            print(f"\n-- by {xname} --")
            show(out["cohorts"][cname][xname]["rows"])

    for key, rec in out["strata"].items():
        print(f"\n=== strata {key}: n={rec['n']} (gap>=0.05) ===")
        for xname in ["absolute_pS0", "relative_pS0_over_pT1"]:
            print(f"-- by {xname} --")
            show(rec[xname])
    print(f"\nsaved {OUT/'repair_vs_prob.json'}")


if __name__ == "__main__":
    main()
