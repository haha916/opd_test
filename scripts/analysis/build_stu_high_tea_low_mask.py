#!/usr/bin/env python
"""Positions with high student entropy, low teacher entropy and large RKL.

  H_S > --student-entropy (default 1.0)
  H_T < --teacher-entropy (default 1.0)
  RKL1 > --min-rkl         (default 0.2)

With the defaults this selects 2,250 / 86,803 positions (2.59% of the pool,
15.7% of total RKL): the student is uncertain while the teacher is relatively
confident and the two distributions diverge strongly.

Output layout matches the other position masks (traj, pos, flags) and can be
passed directly to ``train_fixed_pool_position_mask_loss.py``.

Example:
  python -I scripts/analysis/build_stu_high_tea_low_mask.py \
    --positions outputs/shape_arms_20261116/positions.npz \
    --out outputs/stu_high_tea_low_20261127
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
POSITIONS = REPO / "outputs/shape_arms_20261116/positions.npz"
OUT = REPO / "outputs/stu_high_tea_low_20261127"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default=str(POSITIONS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--student-entropy", type=float, default=1.0)
    ap.add_argument("--teacher-entropy", type=float, default=1.0)
    ap.add_argument("--min-rkl", type=float, default=0.2)
    ap.add_argument("--flag", default="hs_gt1_ht_lt1_rkl02")
    args = ap.parse_args()

    z = np.load(args.positions)
    traj = z["traj"].astype(np.int32)
    pos = z["pos"].astype(np.int32)
    hs = z["hs"].astype(np.float32)
    ht = z["ht"].astype(np.float32)
    rkl1 = z["rkl1"].astype(np.float32)
    broad = z["broad_broad"].astype(bool)
    broad_sharp = z["broad_sharp"].astype(bool)

    mask = ((hs > args.student_entropy)
            & (ht < args.teacher_entropy)
            & (rkl1 > args.min_rkl))
    if mask.sum() == 0:
        raise SystemExit("mask is empty; check thresholds")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "positions.npz",
        traj=traj, pos=pos,
        **{args.flag: mask},
        broad_broad=broad, broad_sharp=broad_sharp,
        hs=hs, ht=ht, rkl1=rkl1,
    )

    sel = mask
    q1 = (hs > args.student_entropy) & (ht < args.teacher_entropy)
    q2 = (hs > args.student_entropy) & (ht >= args.teacher_entropy)
    q3 = (hs <= args.student_entropy) & (ht < args.teacher_entropy)
    q4 = (hs <= args.student_entropy) & (ht >= args.teacher_entropy)
    summary = {
        "source": str(args.positions),
        "definition": (f"H_S>{args.student_entropy}, "
                       f"H_T<{args.teacher_entropy}, "
                       f"RKL1>{args.min_rkl}"),
        "flag": args.flag,
        "n_all": int(len(mask)),
        "n_selected": int(sel.sum()),
        "frac_pool": float(sel.mean()),
        "rkl1_mean": float(rkl1[sel].mean()),
        "rkl1_median": float(np.median(rkl1[sel])),
        "rkl_share": float(rkl1[sel].sum() / rkl1.sum()),
        "hs_mean": float(hs[sel].mean()),
        "ht_mean": float(ht[sel].mean()),
        "trajectories_with_any": int(np.unique(traj[sel]).size),
        "quadrants": {
            "hs_gt1_ht_lt1": int(q1.sum()),
            "hs_gt1_ht_ge1": int(q2.sum()),
            "hs_le1_ht_lt1": int(q3.sum()),
            "hs_le1_ht_ge1": int(q4.sum()),
        },
        "n_complement": int((~sel).sum()),
        "n_complement_high_rkl": int(((~sel) & (rkl1 > args.min_rkl)).sum()),
        "n_complement_low_rkl": int(((~sel) & (rkl1 <= args.min_rkl)).sum()),
        "overlap_broad_broad": int((sel & broad).sum()),
        "overlap_broad_sharp": int((sel & broad_sharp).sum()),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
