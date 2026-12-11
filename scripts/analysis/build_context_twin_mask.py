#!/usr/bin/env python
"""Build a context-matched twin mask for the stuck positions.

For each stuck position, among repairable positions within a distribution
caliper (same standardised 11-feature space as the original global-twin
match), choose the one with the highest base-model hidden-state cosine at
the position.  If no candidate is inside the caliper, fall back to the
global 11-feature nearest neighbour.

Outputs context_positions.npz with flags stuck, context_twin, context_merged.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "outputs/stuck_twin_20261116"
OUT = REPO / "outputs/stuck_context_verification_20261116"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stuck-dir", default=str(BASE))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--hidden", default=str(OUT / "base_hidden/checkpoint_hidden.npz"))
    ap.add_argument("--caliper", type=float, default=None,
                    help="distribution-distance caliper; default = p95 of "
                         "the global k=1 match distances")
    args = ap.parse_args()
    stuck_dir, out = Path(args.stuck_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p = np.load(stuck_dir / "positions.npz")
    f = np.load(stuck_dir / "features.npz")
    stuck = p["stuck"].astype(bool)
    rep = p["repairable"].astype(bool)
    traj, pos = p["traj"], p["pos"]
    cols = ["hs", "ht", "ps1", "pt1", "s0", "n_s", "n_t", "cov_t",
            "jac", "rank_t", "rkl"]
    X = np.column_stack([f[c] for c in cols]).astype(np.float64)
    for c in ["n_s", "n_t", "rank_t", "rkl"]:
        j = cols.index(c)
        X[:, j] = np.log1p(X[:, j])
    Xs = StandardScaler().fit_transform(X)

    # global k=1 match distances
    pairs = [(int(r["stuck_canon"]), int(r["rep_canon"]), float(r["distance"]))
             for r in csv.DictReader(open(stuck_dir / "matched_pairs.csv"))
             if r["rank"] == "0"]
    g_dist = np.array([d for _, _, d in pairs])
    caliper = args.caliper if args.caliper is not None else float(
        np.percentile(g_dist, 95))
    print(f"caliper (p95 global k=1 distance) = {caliper:.3f}")

    h = np.load(args.hidden)
    H = h["hidden"].astype(np.float32)
    hrow = h["row"].astype(np.int64)
    hid_of = {int(r): i for i, r in enumerate(hrow)}
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)

    si = np.where(stuck)[0]
    ri = np.where(rep)[0]
    # every stuck/repairable must be in the hidden set
    assert all(int(x) in hid_of for x in si)
    assert all(int(x) in hid_of for x in ri)
    hsi = np.array([hid_of[int(x)] for x in si])
    hri = np.array([hid_of[int(x)] for x in ri])

    # pairwise distribution distances and hidden cosine
    D = np.sqrt(((Xs[si][:, None, :] - Xs[ri][None, :, :]) ** 2).sum(-1))
    C = Hn[hsi] @ Hn[hri].T

    chosen = np.full(len(si), -1, dtype=int)
    chosen_dist = np.full(len(si), np.nan)
    chosen_cos = np.full(len(si), np.nan)
    fallback = np.zeros(len(si), dtype=bool)
    for k in range(len(si)):
        ok = np.where(D[k] <= caliper)[0]
        if len(ok) == 0:
            # fall back to the global 11-feature NN
            j = int(np.argmin(D[k]))
            fallback[k] = True
        else:
            j = int(ok[np.argmax(C[k, ok])])
        chosen[k] = j
        chosen_dist[k] = D[k, j]
        chosen_cos[k] = C[k, j]

    rep_chosen = ri[chosen]
    unique_twins = np.unique(rep_chosen)
    context_twin = np.zeros(len(stuck), dtype=bool)
    context_twin[unique_twins] = True
    context_merged = stuck | context_twin

    same_traj = np.array([traj[a] == traj[b] for a, b in zip(si, rep_chosen)])

    # compare with global twins (base hidden cosine)
    g_cos = np.array([C[k, int(np.where(ri == b)[0][0])]
                      for k, (a, b, d) in enumerate(pairs)])
    g_traj = np.array([traj[a] == traj[b] for a, b, _ in pairs])

    np.savez_compressed(
        out / "context_positions.npz",
        traj=traj.astype(np.int32), pos=pos.astype(np.int32),
        stuck=stuck, context_twin=context_twin, context_merged=context_merged,
        dist=chosen_dist.astype(np.float32),
        hidden_cos=chosen_cos.astype(np.float32),
        same_traj=same_traj, fallback=fallback,
    )
    summary = {
        "caliper": caliper,
        "n_stuck": int(stuck.sum()),
        "n_repairable": int(rep.sum()),
        "n_context_twin_unique": int(context_twin.sum()),
        "n_context_merged": int(context_merged.sum()),
        "n_fallback": int(fallback.sum()),
        "context": {
            "same_traj_frac": float(same_traj.mean()),
            "dist_median": float(np.median(chosen_dist)),
            "dist_p90": float(np.percentile(chosen_dist, 90)),
            "hidden_cos_median": float(np.median(chosen_cos)),
            "hidden_cos_mean": float(chosen_cos.mean()),
            "n_stuck_with_hidden_cos_gt_0.5": int((chosen_cos > 0.5).sum()),
        },
        "global": {
            "same_traj_frac": float(g_traj.mean()),
            "dist_median": float(np.median(g_dist)),
            "hidden_cos_median": float(np.median(g_cos)),
            "hidden_cos_mean": float(g_cos.mean()),
            "n_stuck_with_hidden_cos_gt_0.5": int((g_cos > 0.5).sum()),
        },
    }
    with open(out / "context_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
