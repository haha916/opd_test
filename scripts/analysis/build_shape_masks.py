#!/usr/bin/env python
"""Four entropy-shape masks at step 1.

  sharp_sharp : H_S < 0.5 and H_T < 0.5
  sharp_broad : H_S < 0.5 and H_T >= 0.5
  broad_sharp : H_S >= 0.5 and H_T < 0.5
  broad_broad : H_S >= 0.5 and H_T >= 0.5

H_S/H_T are computed on the union of student/teacher top-60 (renormalised).
Output layout matches the position-mask trainers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/shape_arms_20261116"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--entropy-threshold", type=float, default=0.5)
    ap.add_argument("--min-rkl", type=float, default=0.0,
                    help="only keep positions with RKL1 > this value")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(run / "step_0001.npz", allow_pickle=False))
    u = d["u_ids"]
    s = d["u_s_logp"].astype(np.float32)
    t = d["u_t_logp"].astype(np.float32)
    valid = u >= 0
    s = np.where(valid, s, -np.inf)
    t = np.where(valid, t, -np.inf)
    lz_s = np.logaddexp.reduce(s, axis=1)
    lz_t = np.logaddexp.reduce(t, axis=1)
    lp = s - lz_s[:, None]
    lq = t - lz_t[:, None]
    ps = np.exp(lp)
    pt = np.exp(lq)
    rkl = np.where(valid, ps * (lp - lq), 0.0).sum(1)
    hs = -np.where(valid, ps * lp, 0.0).sum(1)
    ht = -np.where(valid, pt * lq, 0.0).sum(1)
    tset = (pt > 0.01) & valid
    scov = (ps > 0.01) & valid
    unc = (pt * (tset & ~scov)).sum(1)

    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    tlens = np.zeros(64, dtype=int)
    tlens[tr] = lens
    coff = np.concatenate([[0], np.cumsum(tlens)])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n) for n in lens])
    idx = coff[rt] + rp

    def toc(a):
        o = np.empty(len(a), dtype=a.dtype)
        o[idx] = a
        return o

    rkl, hs, ht, unc = toc(rkl), toc(hs), toc(ht), toc(unc)
    traj = np.repeat(np.arange(64), tlens)
    pos = np.concatenate([np.arange(x) for x in tlens])
    th = args.entropy_threshold
    quads = {
        "sharp_sharp": (hs < th) & (ht < th),
        "sharp_broad": (hs < th) & (ht >= th),
        "broad_sharp": (hs >= th) & (ht < th),
        "broad_broad": (hs >= th) & (ht >= th),
    }
    rkl_keep = rkl > args.min_rkl
    quads = {k: v & rkl_keep for k, v in quads.items()}
    masks = list(quads.values())
    assert all(m.sum() > 0 for m in masks)

    np.savez_compressed(
        out / "positions.npz",
        traj=traj.astype(np.int32), pos=pos.astype(np.int32),
        **{k: v for k, v in quads.items()},
        hs=hs.astype(np.float32), ht=ht.astype(np.float32),
        rkl1=rkl.astype(np.float32), unc1=unc.astype(np.float32),
    )
    summary = {
        "source": str(run),
        "entropy_threshold": th,
        "min_rkl": args.min_rkl,
        "n_all": int(len(hs)),
        "n_rkl_gt_min": int(rkl_keep.sum()),
        "groups": {},
    }
    for k, m in quads.items():
        summary["groups"][k] = {
            "n": int(m.sum()), "frac_pool": float(m.mean()),
            "rkl1_mean": float(rkl[m].mean()),
            "rkl1_median": float(np.median(rkl[m])),
            "frac_rkl1_lt_0.01": float(np.mean(rkl[m] < 0.01)),
            "full_cov1_frac": float(np.mean(unc[m] <= 0)),
            "hs_mean": float(hs[m].mean()), "ht_mean": float(ht[m].mean()),
            "trajectories_with_any": int(np.unique(traj[m]).size),
        }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
