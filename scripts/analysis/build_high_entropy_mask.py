#!/usr/bin/env python
"""Build a stricter high-entropy mask from the step-1 shape-mask features.

Starting from ``broad_broad`` (H_S>=0.5, H_T>=0.5, RKL1>0.2), keep positions
whose *both* union-renormalised entropies are at least
``--entropy-threshold``.  The default 1.0 gives 4,480 positions.

The output layout matches the other position masks (traj, pos, flags) so it
can be passed directly to ``train_fixed_pool_position_mask_loss.py``.

Example:
  python -I scripts/analysis/build_high_entropy_mask.py \
    --positions outputs/shape_arms_20261116/positions.npz \
    --entropy-threshold 1.0 \
    --out outputs/highent1_20261127
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
POSITIONS = REPO / "outputs/shape_arms_20261116/positions.npz"
OUT = REPO / "outputs/highent1_20261127"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default=str(POSITIONS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--entropy-threshold", type=float, default=1.0)
    ap.add_argument("--flag", default="high_entropy_1p0")
    args = ap.parse_args()

    z = np.load(args.positions)
    traj = z["traj"].astype(np.int32)
    pos = z["pos"].astype(np.int32)
    broad = z["broad_broad"].astype(bool)
    hs = z["hs"].astype(np.float32)
    ht = z["ht"].astype(np.float32)
    rkl1 = z["rkl1"].astype(np.float32)

    th = args.entropy_threshold
    mask = broad & (hs >= th) & (ht >= th)
    if mask.sum() == 0:
        raise SystemExit(f"no positions with H_S,H_T >= {th}")
    if (mask & ~broad).any():
        raise SystemExit("mask escaped broad_broad; check inputs")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "positions.npz",
        traj=traj, pos=pos,
        **{args.flag: mask},
        broad_broad=broad,
        hs=hs, ht=ht, rkl1=rkl1,
    )

    selected = mask
    summary = {
        "source": str(args.positions),
        "definition": (f"broad_broad (H_S>=0.5, H_T>=0.5, RKL1>0.2) "
                       f"AND H_S>={th} AND H_T>={th}"),
        "flag": args.flag,
        "entropy_threshold": th,
        "n_all": int(len(mask)),
        "n_broad_broad": int(broad.sum()),
        "n_selected": int(selected.sum()),
        "frac_pool": float(selected.mean()),
        "frac_broad_broad": float(selected.sum() / broad.sum()),
        "rkl1_mean": float(rkl1[selected].mean()),
        "rkl1_median": float(np.median(rkl1[selected])),
        "rkl_share": float(rkl1[selected].sum() / rkl1.sum()),
        "hs_mean": float(hs[selected].mean()),
        "ht_mean": float(ht[selected].mean()),
        "trajectories_with_any": int(np.unique(traj[selected]).size),
        "n_high_minus_selected": int((broad & ~selected).sum()),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
