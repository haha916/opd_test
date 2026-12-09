#!/usr/bin/env python
"""Positions with a large KL drop but incomplete teacher>1% support coverage.

Source: the full-RKL 500-step run (step 1 / step 500 union records).

  kl_drop_partial_cov:
    RKL1 >= --min-rkl
    (RKL1-RKL500)/RKL1 >= --min-rel-drop
    at step 500, at least one teacher token with p_T>1% has p_S<=1%
    (uncovered teacher mass > 0)

Output mask layout matches the other position masks: traj, pos, flags.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/partial_cov_20261116"


def arrays(d: dict) -> dict:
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
    return {
        "rkl": rkl, "unc": unc, "n_unc": (tset & ~scov).sum(1),
        "n_t": tset.sum(1), "cov_t": 1.0 - unc,
        "hs": -np.where(valid, ps * lp, 0.0).sum(1),
        "ht": -np.where(valid, pt * lq, 0.0).sum(1),
    }


def canonicalize(d: dict, arrays_in: dict, coff: np.ndarray) -> dict:
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n) for n in lens])
    idx = coff[rt] + rp
    out = {}
    for k, a in arrays_in.items():
        o = np.empty(len(a), dtype=a.dtype)
        o[idx] = a
        out[k] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-rkl", type=float, default=0.3)
    ap.add_argument("--min-rel-drop", type=float, default=0.5)
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d1 = dict(np.load(run / "step_0001.npz", allow_pickle=False))
    d5 = dict(np.load(run / "step_0500.npz", allow_pickle=False))
    f1 = arrays(d1)
    f5 = arrays(d5)
    tr = d1["traj_indices_all"]
    lens = np.diff(d1["offsets_all"])
    tlens = np.zeros(64, dtype=int)
    tlens[tr] = lens
    coff = np.concatenate([[0], np.cumsum(tlens)])
    a = canonicalize(d1, f1, coff)
    b = canonicalize(d5, f5, coff)
    n = len(a["rkl"])
    traj = np.repeat(np.arange(64), tlens)
    pos = np.concatenate([np.arange(x) for x in tlens])

    rkl1, rkl5 = a["rkl"], b["rkl"]
    rel = (rkl1 - rkl5) / np.maximum(rkl1, 1e-9)
    sel = ((rkl1 >= args.min_rkl) & (rel >= args.min_rel_drop)
           & (b["unc"] > 0.0))

    np.savez_compressed(
        out / "positions.npz",
        traj=traj.astype(np.int32), pos=pos.astype(np.int32),
        partial_cov=sel,
        rkl1=rkl1.astype(np.float32), rkl500=rkl5.astype(np.float32),
        rel_drop=rel.astype(np.float32),
        unc1=a["unc"].astype(np.float32), unc500=b["unc"].astype(np.float32),
        n_unc500=b["n_unc"].astype(np.int16),
        n_t500=b["n_t"].astype(np.int16),
    )
    np.savez_compressed(
        out / "features.npz",
        rkl1=rkl1.astype(np.float32), rkl500=rkl5.astype(np.float32),
        rel_drop=rel.astype(np.float32),
        unc1=a["unc"].astype(np.float32), unc500=b["unc"].astype(np.float32),
        n_t1=a["n_t"].astype(np.int16), n_t500=b["n_t"].astype(np.int16),
        n_unc1=a["n_unc"].astype(np.int16), n_unc500=b["n_unc"].astype(np.int16),
        hs1=a["hs"].astype(np.float32), ht1=a["ht"].astype(np.float32),
        hs500=b["hs"].astype(np.float32), ht500=b["ht"].astype(np.float32),
    )

    m = sel
    summary = {
        "source": str(run),
        "definition": {
            "min_rkl1": args.min_rkl,
            "min_rel_drop": args.min_rel_drop,
            "coverage": "at step500, at least one p_T>1% token has p_S<=1%",
        },
        "n_all": int(n),
        "selected": {
            "n": int(m.sum()), "frac_pool": float(m.mean()),
            "trajectories_with_any": int(np.unique(traj[m]).size),
            "rkl1_mean": float(rkl1[m].mean()),
            "rkl1_median": float(np.median(rkl1[m])),
            "rkl500_mean": float(rkl5[m].mean()),
            "rkl500_median": float(np.median(rkl5[m])),
            "rel_drop_mean": float(rel[m].mean()),
            "rel_drop_median": float(np.median(rel[m])),
            "unc1_mean": float(a["unc"][m].mean()),
            "unc500_mean": float(b["unc"][m].mean()),
            "unc500_median": float(np.median(b["unc"][m])),
            "n_unc500_median": float(np.median(b["n_unc"][m])),
            "n_t500_median": float(np.median(b["n_t"][m])),
            "hs1_mean": float(a["hs"][m].mean()),
            "ht1_mean": float(a["ht"][m].mean()),
            "hs500_mean": float(b["hs"][m].mean()),
            "ht500_mean": float(b["ht"][m].mean()),
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/positions.npz, features.npz, summary.json")


if __name__ == "__main__":
    main()
