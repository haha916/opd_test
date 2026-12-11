#!/usr/bin/env python
"""Build an entropy-quadrant position mask with a base-RKL floor.

Default targets positions where the student is confident and the teacher is
uncertain:

  H_S < --student-entropy (default 1.0)
  H_T > --teacher-entropy (default 1.0)
  RKL1 > --min-rkl         (default 0.2)

Use --student-mode gt / --teacher-mode lt for the opposite quadrant.
Output layout matches the other position masks (traj, pos, flags).

Example:
  python -I scripts/analysis/build_entropy_quadrant_mask.py \
    --student-mode lt --teacher-mode gt \
    --out outputs/stu_low_tea_high_20261127
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
POSITIONS = REPO / "outputs/shape_arms_20261116/positions.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default=str(POSITIONS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--student-mode", choices=["gt", "lt"], default="lt")
    ap.add_argument("--teacher-mode", choices=["gt", "lt"], default="gt")
    ap.add_argument("--student-entropy", type=float, default=1.0)
    ap.add_argument("--teacher-entropy", type=float, default=1.0)
    ap.add_argument("--min-rkl", type=float, default=0.2)
    ap.add_argument("--flag", default=None)
    args = ap.parse_args()

    flag = args.flag
    if flag is None:
        sq = "gt" if args.student_mode == "gt" else "lt"
        tq = "gt" if args.teacher_mode == "gt" else "lt"
        flag = f"hs_{sq}{args.student_entropy:g}_ht_{tq}{args.teacher_entropy:g}_rkl{args.min_rkl:g}"

    z = np.load(args.positions)
    traj = z["traj"].astype(np.int32)
    pos = z["pos"].astype(np.int32)
    hs = z["hs"].astype(np.float32)
    ht = z["ht"].astype(np.float32)
    rkl1 = z["rkl1"].astype(np.float32)
    flags = {
        name: z[name].astype(bool)
        for name in ("broad_broad", "broad_sharp", "sharp_broad", "sharp_sharp")
    }

    s_cond = (hs > args.student_entropy if args.student_mode == "gt"
              else hs < args.student_entropy)
    t_cond = (ht > args.teacher_entropy if args.teacher_mode == "gt"
              else ht < args.teacher_entropy)
    mask = s_cond & t_cond & (rkl1 > args.min_rkl)
    if mask.sum() == 0:
        raise SystemExit("mask is empty; check thresholds")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "positions.npz",
        traj=traj, pos=pos, **{flag: mask},
        hs=hs, ht=ht, rkl1=rkl1, **flags,
    )

    sel = mask
    q1 = (hs > 1.0) & (ht < 1.0)
    q2 = (hs > 1.0) & (ht >= 1.0)
    q3 = (hs <= 1.0) & (ht < 1.0)
    q4 = (hs <= 1.0) & (ht >= 1.0)
    summary = {
        "source": str(args.positions),
        "definition": (f"H_S {args.student_mode} {args.student_entropy}, "
                       f"H_T {args.teacher_mode} {args.teacher_entropy}, "
                       f"RKL1>{args.min_rkl}"),
        "flag": flag,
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
        "overlap": {k: int((sel & v).sum()) for k, v in flags.items()},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
