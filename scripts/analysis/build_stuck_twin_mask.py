#!/usr/bin/env python
"""Build a mask of "stuck" high-RKL positions plus distribution-matched
"repairable twins".

Stuck: RKL1 >= --min-rkl, relative RKL drop after the full-RKL 500-step run
       < --max-drop.
Repairable: RKL1 >= --min-rkl, relative drop >= --min-rep-drop.
For every stuck position, take the k nearest repairable positions in a
standardised distribution-feature space (student/teacher entropy, top1
probabilities, p_S(teacher top1), support sizes/coverage, teacher-top1 rank,
initial RKL).  The merged mask is the union of the stuck positions and the
matched repairable positions.

The mask npz uses the same layout as the other position masks:
  traj int32 (N,), pos int32 (N,), plus one boolean flag per set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/stuck_twin_20261116"


def features(d: dict) -> dict:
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
    ps1 = ps.max(1)
    pt1 = pt.max(1)
    st = ps.argmax(1)
    tt = pt.argmax(1)
    s0 = ps[np.arange(len(ps)), tt]
    same = st == tt
    n_s = (ps > 0.01).sum(1)
    n_t = (pt > 0.01).sum(1)
    cov_t = (pt * (ps > 0.01)).sum(1)
    jac = (((ps > 0.01) & (pt > 0.01)).sum(1)
           / (((ps > 0.01) | (pt > 0.01)).sum(1) + 1e-12))
    rank_t = np.argsort(-ps, axis=1).argsort(1)[np.arange(len(ps)), tt] + 1
    return {
        "rkl": rkl, "hs": hs, "ht": ht, "ps1": ps1, "pt1": pt1,
        "s0": s0, "same_top1": same, "n_s": n_s, "n_t": n_t,
        "cov_t": cov_t, "jac": jac, "rank_t": rank_t,
    }


def canonicalize(d: dict, arrays: dict, coff: np.ndarray) -> dict:
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n) for n in lens])
    idx = coff[rt] + rp
    out = {}
    for k, a in arrays.items():
        o = np.empty(len(a), dtype=a.dtype)
        o[idx] = a
        out[k] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-rkl", type=float, default=1.0)
    ap.add_argument("--max-drop", type=float, default=0.10)
    ap.add_argument("--min-rep-drop", type=float, default=0.50)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d1 = dict(np.load(run / "step_0001.npz", allow_pickle=False))
    d5 = dict(np.load(run / "step_0500.npz", allow_pickle=False))
    f1 = features(d1)
    f5 = features(d5)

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
    stuck = (rkl1 >= args.min_rkl) & (rel < args.max_drop)
    rep = (rkl1 >= args.min_rkl) & (rel >= args.min_rep_drop)

    feat_cols = ["hs", "ht", "ps1", "pt1", "s0", "n_s", "n_t",
                 "cov_t", "jac", "rank_t", "rkl"]
    X = np.column_stack([a[c] for c in feat_cols]).astype(np.float64)
    for c in ["n_s", "n_t", "rank_t", "rkl"]:
        j = feat_cols.index(c)
        X[:, j] = np.log1p(X[:, j])
    Xs = StandardScaler().fit_transform(X)

    rep_idx = np.where(rep)[0]
    stuck_idx = np.where(stuck)[0]
    nn = NearestNeighbors(n_neighbors=min(args.k, len(rep_idx)),
                          metric="euclidean").fit(Xs[rep_idx])
    dist, idx = nn.kneighbors(Xs[stuck_idx])
    matched_rep = np.unique(rep_idx[idx.ravel()])
    merged = np.union1d(stuck_idx, matched_rep)
    matched_flag = np.zeros(n, dtype=bool)
    matched_flag[matched_rep] = True
    merged_flag = np.zeros(n, dtype=bool)
    merged_flag[merged] = True

    np.savez_compressed(
        out / "positions.npz",
        traj=traj.astype(np.int32),
        pos=pos.astype(np.int32),
        stuck=stuck,
        repairable=rep,
        matched_repairable=matched_flag,
        merged=merged_flag,
        rkl1=rkl1.astype(np.float32),
        rkl500=rkl5.astype(np.float32),
        rel_drop=rel.astype(np.float32),
    )
    np.savez_compressed(
        out / "features.npz",
        **{k: a[k].astype(np.float32) for k in feat_cols},
        rkl500=rkl5.astype(np.float32),
        rel_drop=rel.astype(np.float32),
    )

    def stats(mask):
        return {
            "n": int(mask.sum()),
            "frac_pool": float(mask.mean()),
            "rkl1_mean": float(rkl1[mask].mean()),
            "rkl1_median": float(np.median(rkl1[mask])),
            "rkl500_mean": float(rkl5[mask].mean()),
            "rel_drop_mean": float(rel[mask].mean()),
            "hs_mean": float(a["hs"][mask].mean()),
            "ht_mean": float(a["ht"][mask].mean()),
            "ps1_mean": float(a["ps1"][mask].mean()),
            "pt1_mean": float(a["pt1"][mask].mean()),
            "s0_mean": float(a["s0"][mask].mean()),
            "cov_t_mean": float(a["cov_t"][mask].mean()),
            "rank_t_mean": float(a["rank_t"][mask].mean()),
            "same_top1_frac": float(a["same_top1"][mask].mean()),
            "teacher_top1_covered_frac": float(
                (a["s0"][mask] > 0.01).mean()),
            "trajectories_with_any": int(
                np.unique(traj[mask]).size),
        }

    summary = {
        "source": str(run),
        "definition": {
            "stuck": f"RKL1>={args.min_rkl}, rel drop<{args.max_drop}",
            "repairable": f"RKL1>={args.min_rkl}, rel drop>={args.min_rep_drop}",
            "match": f"k={args.k} nearest repairable in {len(feat_cols)}-dim "
                     "standardised distribution features",
            "features": feat_cols,
        },
        "n_all": int(n),
        "stuck": stats(stuck),
        "repairable": stats(rep),
        "matched_repairable": stats(matched_flag),
        "merged": stats(merged_flag),
        "matched_pairs": {
            "n_pairs": int(len(stuck_idx) * args.k),
            "n_unique_rep": int(len(matched_rep)),
            "dist_median": float(np.median(dist)),
            "dist_p90": float(np.percentile(dist, 90)),
            "dist_max": float(dist.max()),
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # matched-pair table for later inspection
    with open(out / "matched_pairs.csv", "w") as f:
        f.write("stuck_canon,rank,rep_canon,distance\n")
        for i, s in enumerate(stuck_idx):
            for r in range(args.k):
                f.write(f"{s},{r},{rep_idx[idx[i, r]]},{dist[i, r]:.6f}\n")

    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/positions.npz, features.npz, summary.json, "
          f"matched_pairs.csv")


if __name__ == "__main__":
    main()
