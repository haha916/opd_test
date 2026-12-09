#!/usr/bin/env python
"""Build the shared 760-position set for the mixed-loss 3-arm run (2026-12-02).

Design
------
Use the joint4 paired masks (``bal_joint4_HL`` / ``bal_joint4_LH``, 760 each,
joint RKL/FKL-matched) and draw a fixed random subsample of 380 + 380.
All three training arms share exactly these 760 positions; only the per-position
loss assignment differs:

  benefit : HL -> RKL , LH -> FKL   (direction supported by the joint4 8-arm run)
  reverse : HL -> FKL , LH -> RKL   (direction-reversal control)
  half    : within each quadrant, a random half uses FKL (190 + 190)

Every assignment has 380 RKL / 380 FKL positions, so the loss budget is the
same as the original joint4 arms (760 positions per arm).

Outputs (written to --out-dir)
------------------------------
positions_mixed.npz
    Original pool arrays (traj/pos/hs/ht/rkl1/rkl/fkl) plus flags:
      mix_common_760      all 760 shared training positions
      mix_hl_380          the 380 HL positions
      mix_lh_380          the 380 LH positions
      mix_fkl_benefit     380 FKL positions for the benefit arm
      mix_fkl_reverse     380 FKL positions for the reverse arm
      mix_fkl_half        FKL positions for the half arm (190 HL + 190 LH)
      mix_half_fkl_hl     the 190 HL positions assigned FKL in half
      mix_half_fkl_lh     the 190 LH positions assigned FKL in half
summary.json            sampling / balance statistics
selected_positions.csv  per-position record of the 760 points

Example
-------
  python -I scripts/analysis/build_mixed_loss_positions.py \
    --positions-npz tasks/joint4_paired_20261129/positions.npz \
    --out-dir tasks/mixed_loss_3arm_20261202
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_POSITIONS = REPO / "tasks/joint4_paired_20261129/positions.npz"

SEED_SAMPLE = 20261202
SEED_HALF = 20261203
N_PER_QUADRANT = 380
N_HALF_FKL = 190


def dist(v):
    v = np.asarray(v, dtype=np.float64)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "p10": float(np.quantile(v, 0.10)),
        "median": float(np.median(v)),
        "p90": float(np.quantile(v, 0.90)),
    }


def smd(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions-npz", default=str(DEFAULT_POSITIONS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-sample", type=int, default=SEED_SAMPLE)
    ap.add_argument("--seed-half", type=int, default=SEED_HALF)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.positions_npz)
    full_hl_idx = np.where(d["bal_joint4_HL"].astype(bool))[0]
    full_lh_idx = np.where(d["bal_joint4_LH"].astype(bool))[0]
    if len(full_hl_idx) != 760 or len(full_lh_idx) != 760:
        raise SystemExit(
            f"expected 760/760 joint4 positions, got "
            f"{len(full_hl_idx)}/{len(full_lh_idx)}")

    rng = np.random.default_rng(args.seed_sample)
    hl_idx = np.sort(rng.choice(full_hl_idx, N_PER_QUADRANT, replace=False))
    lh_idx = np.sort(rng.choice(full_lh_idx, N_PER_QUADRANT, replace=False))

    rng_half = np.random.default_rng(args.seed_half)
    half_fkl_hl = np.sort(
        rng_half.choice(hl_idx, N_HALF_FKL, replace=False))
    half_fkl_lh = np.sort(
        rng_half.choice(lh_idx, N_HALF_FKL, replace=False))

    n = len(d["traj"])
    common = np.zeros(n, dtype=bool)
    common[hl_idx] = True
    common[lh_idx] = True

    hl_flag = np.zeros(n, dtype=bool)
    hl_flag[hl_idx] = True
    lh_flag = np.zeros(n, dtype=bool)
    lh_flag[lh_idx] = True

    fkl_benefit = lh_flag.copy()
    fkl_reverse = hl_flag.copy()

    half_hl = np.zeros(n, dtype=bool)
    half_hl[half_fkl_hl] = True
    half_lh = np.zeros(n, dtype=bool)
    half_lh[half_fkl_lh] = True
    fkl_half = half_hl | half_lh

    assert int(common.sum()) == 760
    assert int(hl_flag.sum()) == 380 and int(lh_flag.sum()) == 380
    assert int(fkl_benefit.sum()) == 380
    assert int(fkl_reverse.sum()) == 380
    assert int(fkl_half.sum()) == 380
    assert int((hl_flag & fkl_benefit).sum()) == 0
    assert int((lh_flag & fkl_reverse).sum()) == 0
    assert int((fkl_half & hl_flag).sum()) == 190
    assert int((fkl_half & lh_flag).sum()) == 190
    assert int((fkl_benefit & ~common).sum()) == 0
    assert int((fkl_reverse & ~common).sum()) == 0
    assert int((fkl_half & ~common).sum()) == 0

    out_npz = out_dir / "positions_mixed.npz"
    np.savez_compressed(
        out_npz,
        traj=d["traj"], pos=d["pos"], hs=d["hs"], ht=d["ht"],
        rkl1=d["rkl1"], rkl=d["rkl"], fkl=d["fkl"],
        orig_HH=d["orig_HH"], orig_HL=d["orig_HL"],
        orig_LH=d["orig_LH"], orig_LL=d["orig_LL"],
        bal_joint4_HL=d["bal_joint4_HL"], bal_joint4_LH=d["bal_joint4_LH"],
        mix_common_760=common,
        mix_hl_380=hl_flag, mix_lh_380=lh_flag,
        mix_fkl_benefit=fkl_benefit,
        mix_fkl_reverse=fkl_reverse,
        mix_fkl_half=fkl_half,
        mix_half_fkl_hl=half_hl, mix_half_fkl_lh=half_lh,
    )

    # ---- statistics -------------------------------------------------------
    full_mask = d["bal_joint4_HL"].astype(bool) | d["bal_joint4_LH"].astype(bool)

    def group_stats(idx_sel, idx_full):
        r_sel, f_sel = d["rkl"][idx_sel], d["fkl"][idx_sel]
        r_full, f_full = d["rkl"][idx_full], d["fkl"][idx_full]
        return {
            "rkl_subset": dist(r_sel), "rkl_full": dist(r_full),
            "fkl_subset": dist(f_sel), "fkl_full": dist(f_full),
            "smd_rkl": smd(r_sel, r_full), "smd_fkl": smd(f_sel, f_full),
            "std_ratio_rkl": float(r_sel.std(ddof=1) / r_full.std(ddof=1)),
            "std_ratio_fkl": float(f_sel.std(ddof=1) / f_full.std(ddof=1)),
        }

    traj_counts = {
        "hl_trajectories": int(np.unique(d["traj"][hl_idx]).size),
        "lh_trajectories": int(np.unique(d["traj"][lh_idx]).size),
        "hl_range": [int(d["pos"][hl_idx].min()), int(d["pos"][hl_idx].max())],
        "lh_range": [int(d["pos"][lh_idx].min()), int(d["pos"][lh_idx].max())],
    }

    arms = {
        "benefit": {
            "assignment": "HL->RKL, LH->FKL",
            "fkl_flag": "mix_fkl_benefit",
            "counts": {
                "HL_rkl": int((hl_flag & ~fkl_benefit).sum()),
                "HL_fkl": int((hl_flag & fkl_benefit).sum()),
                "LH_rkl": int((lh_flag & ~fkl_benefit).sum()),
                "LH_fkl": int((lh_flag & fkl_benefit).sum()),
            },
        },
        "reverse": {
            "assignment": "HL->FKL, LH->RKL",
            "fkl_flag": "mix_fkl_reverse",
            "counts": {
                "HL_rkl": int((hl_flag & ~fkl_reverse).sum()),
                "HL_fkl": int((hl_flag & fkl_reverse).sum()),
                "LH_rkl": int((lh_flag & ~fkl_reverse).sum()),
                "LH_fkl": int((lh_flag & fkl_reverse).sum()),
            },
        },
        "half": {
            "assignment": "within each quadrant, random half FKL",
            "fkl_flag": "mix_fkl_half",
            "counts": {
                "HL_rkl": int((hl_flag & ~fkl_half).sum()),
                "HL_fkl": int((hl_flag & fkl_half).sum()),
                "LH_rkl": int((lh_flag & ~fkl_half).sum()),
                "LH_fkl": int((lh_flag & fkl_half).sum()),
            },
        },
    }

    summary = {
        "source_positions_npz": str(args.positions_npz),
        "out_positions_npz": str(out_npz),
        "seed_sample": args.seed_sample,
        "seed_half": args.seed_half,
        "n_per_quadrant": N_PER_QUADRANT,
        "n_common": int(common.sum()),
        "n_hl": int(hl_flag.sum()),
        "n_lh": int(lh_flag.sum()),
        "quadrant_stats": {
            "HL": group_stats(hl_idx, full_hl_idx),
            "LH": group_stats(lh_idx, full_lh_idx),
        },
        "trajectories": traj_counts,
        "arms": arms,
        "notes": {
            "rkl": "KL(student||teacher)",
            "fkl": "KL(teacher||student)",
            "direction": ("benefit = HL->RKL, LH->FKL (joint4 8-arm result); "
                          "reverse = the swapped assignment"),
        },
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "selected_positions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "traj", "pos", "quadrant", "hs", "ht",
                    "rkl", "fkl", "benefit_loss", "reverse_loss",
                    "half_loss"])
        for i in sorted(list(hl_idx) + list(lh_idx)):
            quad = "HL" if hl_flag[i] else "LH"
            w.writerow([
                i, int(d["traj"][i]), int(d["pos"][i]), quad,
                f"{d['hs'][i]:.6f}", f"{d['ht'][i]:.6f}",
                f"{d['rkl'][i]:.6f}", f"{d['fkl'][i]:.6f}",
                "FKL" if fkl_benefit[i] else "RKL",
                "FKL" if fkl_reverse[i] else "RKL",
                "FKL" if fkl_half[i] else "RKL",
            ])

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
