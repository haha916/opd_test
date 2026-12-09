#!/usr/bin/env python
"""Mask of positions that are already nearly aligned (RKL1 < threshold).

Source: full-RKL 500-step run, step 1 union records.  These positions have
tiny initial KL and (almost) full teacher>1% coverage; training RKL only on
them is a "do nothing / easy positions" control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/lowkl_20261116"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-rkl", type=float, default=0.01)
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
    tset = (pt > 0.01) & valid
    scov = (ps > 0.01) & valid
    unc = (pt * (tset & ~scov)).sum(1)
    full_cov = unc <= 0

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

    rkl = toc(rkl)
    unc = toc(unc)
    full_cov = toc(full_cov)
    traj = np.repeat(np.arange(64), tlens)
    pos = np.concatenate([np.arange(x) for x in tlens])
    sel = rkl < args.max_rkl

    np.savez_compressed(
        out / "positions.npz",
        traj=traj.astype(np.int32), pos=pos.astype(np.int32),
        lowkl=sel, rkl1=rkl.astype(np.float32),
        unc1=unc.astype(np.float32), full_cov1=full_cov,
    )
    summary = {
        "source": str(run),
        "definition": f"RKL1 < {args.max_rkl}",
        "n_all": int(len(rkl)),
        "selected": {
            "n": int(sel.sum()), "frac_pool": float(sel.mean()),
            "trajectories_with_any": int(np.unique(traj[sel]).size),
            "rkl1_mean": float(rkl[sel].mean()),
            "rkl1_median": float(np.median(rkl[sel])),
            "rkl1_max": float(rkl[sel].max()),
            "rkl1_p90": float(np.percentile(rkl[sel], 90)),
            "frac_exact_zero": float(np.mean(rkl[sel] == 0.0)),
            "frac_lt_1e-4": float(np.mean(rkl[sel] < 1e-4)),
            "frac_lt_1e-3": float(np.mean(rkl[sel] < 1e-3)),
            "full_cov1_frac": float(full_cov[sel].mean()),
            "unc1_mean": float(unc[sel].mean()),
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
