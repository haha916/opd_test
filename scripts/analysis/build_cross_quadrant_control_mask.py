#!/usr/bin/env python
"""Build a cross-quadrant, KL/prompt-matched control mask for joint4.

Motivation
----------
joint4's HL mask selects 760 positions inside the HL entropy quadrant.  To
ask how much of the HL-training benefit is due to entropy selection versus
pure initial-KL selection, build a control mask with:

  - 760 positions drawn from the high-KL pool (RKL1 > 0.2), excluding the
    target quadrant (HL by default) and excluding the 760 target positions;
  - exactly the same prompt composition as the target mask;
  - a per-prompt 1:1 nearest-neighbour match to the target positions in
    standardized (log10 RKL, log10 FKL) space.

The result is a mask with nearly the same initial RKL/FKL distribution and
the same prompt counts as `bal_joint4_HL`, but with HH/LH/LL (no HL) entropy
origins.  Training one arm on this mask gives a clean "KL-only selection"
control against the entropy-selected HL arm.

Example
-------
  /root/miniconda3/envs/verl_opd/bin/python -I \
    scripts/analysis/build_cross_quadrant_control_mask.py \
    --positions-npz tasks/balanced_quadrants_20261128/positions.npz \
    --pool-kl-npz outputs/bal_joint4_20261129/eval/pool_position_kl.npz \
    --selected tasks/balanced_quadrants_20261128/selected_64.json \
    --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --target-flag bal_joint4_HL --target-quadrant HL \
    --flag ctrl_klmatch_HL \
    --out-dir outputs/bal_joint4_20261129/control_masks

Requires scipy (`linear_sum_assignment`); use the verl_opd environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

QUADRANTS = ("HH", "HL", "LH", "LL")


def log(msg: str) -> None:
    print(f"[control-mask] {msg}", flush=True)


def quadrant_masks(hs, ht, r1):
    return {
        "HH": (hs > 1) & (ht > 1) & (r1 > 0.2),
        "HL": (hs > 1) & (ht < 1) & (r1 > 0.2),
        "LH": (hs < 1) & (ht > 1) & (r1 > 0.2),
        "LL": (hs < 1) & (ht < 1) & (r1 > 0.2),
    }


def rkl_fkl_stats(vals, name):
    q = np.quantile(vals, [0.1, 0.5, 0.9])
    return {
        "n": int(len(vals)),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "p10": float(q[0]),
        "median": float(q[1]),
        "p90": float(q[2]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions-npz",
                    default="tasks/balanced_quadrants_20261128/positions.npz")
    ap.add_argument("--pool-kl-npz",
                    default="outputs/bal_joint4_20261129/eval/"
                            "pool_position_kl.npz")
    ap.add_argument("--selected",
                    default="tasks/balanced_quadrants_20261128/"
                            "selected_64.json")
    ap.add_argument("--data",
                    default="outputs/multiquery_fixed_20261109/"
                            "teacher_logp.jsonl")
    ap.add_argument("--target-flag", default="bal_joint4_HL")
    ap.add_argument("--target-quadrant", choices=QUADRANTS, default="HL")
    ap.add_argument("--flag", default="ctrl_klmatch_HL")
    ap.add_argument("--allow-target-quadrant", action="store_true",
                    help="allow non-target positions from the target "
                         "quadrant as candidates (default: exclude it)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    pz = np.load(args.positions_npz)
    pk = np.load(args.pool_kl_npz)
    traj = pz["traj"].astype(np.int64)
    pos = pz["pos"].astype(np.int64)
    assert np.array_equal(traj, pk["traj"].astype(np.int64)), \
        "positions and pool KL traj mismatch"
    assert np.array_equal(pos, pk["pos"].astype(np.int64)), \
        "positions and pool KL pos mismatch"

    hs = pz["hs"].astype(np.float64)
    ht = pz["ht"].astype(np.float64)
    r1 = pz["rkl1"].astype(np.float64)
    rkl = pk["rkl_base"].astype(np.float64)
    fkl = pk["fkl_base"].astype(np.float64)

    target = pz[args.target_flag].astype(bool)
    if target.sum() == 0:
        raise SystemExit(f"target flag {args.target_flag!r} is empty")
    quads = quadrant_masks(hs, ht, r1)
    high = quads["HH"] | quads["HL"] | quads["LH"] | quads["LL"]
    if not np.array_equal(target, target & high):
        raise SystemExit("target is not a subset of high-KL quadrants")

    cand = high & ~target
    if not args.allow_target_quadrant:
        cand &= ~quads[args.target_quadrant]
    log(f"target={int(target.sum())} high={int(high.sum())} "
        f"candidates={int(cand.sum())}")

    rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    prompt_of_traj = np.array(
        [rows[i]["prompt_index"] for i in selected], dtype=np.int64)
    prompt = prompt_of_traj[traj]
    prompts = sorted(set(prompt.tolist()))

    lr = np.log10(np.maximum(rkl, 1e-9))
    lf = np.log10(np.maximum(fkl, 1e-9))
    mu_r, sd_r = lr[high].mean(), lr[high].std()
    mu_f, sd_f = lf[high].mean(), lf[high].std()
    zr = (lr - mu_r) / sd_r
    zf = (lf - mu_f) / sd_f

    selected_idx = []
    distances = []
    prompt_counts = {}
    for p in prompts:
        t = np.where(target & (prompt == p))[0]
        c = np.where(cand & (prompt == p))[0]
        if len(t) == 0:
            continue
        if len(c) < len(t):
            raise SystemExit(
                f"prompt {p}: only {len(c)} candidates for {len(t)} targets")
        cost = ((zr[t][:, None] - zr[c][None, :]) ** 2
                + (zf[t][:, None] - zf[c][None, :]) ** 2)
        ri, ci = linear_sum_assignment(cost)
        selected_idx.extend(c[ci].tolist())
        distances.extend(np.sqrt(cost[ri, ci]).tolist())
        prompt_counts[str(p)] = {
            "target": int(len(t)),
            "control": int(len(ci)),
        }

    selected_idx = np.array(sorted(selected_idx), dtype=np.int64)
    if len(selected_idx) != int(target.sum()):
        raise SystemExit("selected count does not match target count")
    if len(np.unique(selected_idx)) != len(selected_idx):
        raise SystemExit("duplicate positions selected")
    if (target[selected_idx]).any():
        raise SystemExit("control overlaps target")

    control = np.zeros(len(traj), dtype=bool)
    control[selected_idx] = True
    if not args.allow_target_quadrant and (control & quads[args.target_quadrant]).any():
        raise SystemExit("control contains target-quadrant positions")

    # Prompt counts must match exactly.
    for p in prompts:
        if int((control & (prompt == p)).sum()) != int(
                (target & (prompt == p)).sum()):
            raise SystemExit(f"prompt {p} count mismatch")

    # 4x4 joint cell comparison using target quantile edges.
    er = np.quantile(lr[target], np.linspace(0, 1, 5))
    ef = np.quantile(lf[target], np.linspace(0, 1, 5))
    er[0] -= 1e-9
    er[-1] += 1e-9
    ef[0] -= 1e-9
    ef[-1] += 1e-9
    cells_target = np.histogram2d(lr[target], lf[target],
                                  bins=[er, ef])[0].astype(int)
    cells_control = np.histogram2d(lr[control], lf[control],
                                   bins=[er, ef])[0].astype(int)

    t_r = rkl_fkl_stats(rkl[target], "RKL target")
    c_r = rkl_fkl_stats(rkl[control], "RKL control")
    t_f = rkl_fkl_stats(fkl[target], "FKL target")
    c_f = rkl_fkl_stats(fkl[control], "FKL control")
    smd_r = (c_r["mean"] - t_r["mean"]) / t_r["std"]
    smd_f = (c_f["mean"] - t_f["mean"]) / t_f["std"]

    summary = {
        "target_flag": args.target_flag,
        "flag": args.flag,
        "target_quadrant": args.target_quadrant,
        "allow_target_quadrant": bool(args.allow_target_quadrant),
        "candidate_definition": (
            "RKL1>0.2 AND (H_S>1 or H_T>1); target positions excluded; "
            + ("target quadrant allowed" if args.allow_target_quadrant
               else "target quadrant excluded")
        ),
        "n_positions": int(len(traj)),
        "n_high_kl": int(high.sum()),
        "n_target": int(target.sum()),
        "n_candidates": int(cand.sum()),
        "n_control": int(control.sum()),
        "overlap_target": int((control & target).sum()),
        "quadrant_composition": {
            q: int((control & quads[q]).sum()) for q in QUADRANTS
        },
        "quadrant_composition_target": {
            q: int((target & quads[q]).sum()) for q in QUADRANTS
        },
        "rkl_target": t_r,
        "rkl_control": c_r,
        "fkl_target": t_f,
        "fkl_control": c_f,
        "smd_rkl": float(smd_r),
        "smd_fkl": float(smd_f),
        "std_ratio_rkl": float(c_r["std"] / t_r["std"]),
        "std_ratio_fkl": float(c_f["std"] / t_f["std"]),
        "matched_distance": {
            "mean": float(np.mean(distances)),
            "median": float(np.median(distances)),
            "p90": float(np.quantile(distances, 0.9)),
            "max": float(np.max(distances)),
        },
        "cell_counts_target": cells_target.tolist(),
        "cell_counts_control": cells_control.tolist(),
        "cell_abs_diff_sum": int(np.abs(cells_control - cells_target).sum()),
        "cell_abs_diff_max": int(np.abs(cells_control - cells_target).max()),
        "prompt_counts": prompt_counts,
        "standardization": {
            "log10_rkl_mean": float(mu_r), "log10_rkl_std": float(sd_r),
            "log10_fkl_mean": float(mu_f), "log10_fkl_std": float(sd_f),
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "positions_control.npz",
        traj=pz["traj"].astype(np.int32),
        pos=pz["pos"].astype(np.int32),
        hs=pz["hs"].astype(np.float32),
        ht=pz["ht"].astype(np.float32),
        rkl1=pz["rkl1"].astype(np.float32),
        rkl=rkl.astype(np.float32),
        fkl=fkl.astype(np.float32),
        **{args.flag: control},
        **{args.target_flag: target},
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    # CSV of selected positions.
    csv_lines = ["traj,pos,prompt,quadrant,rkl,fkl,hs,ht"]
    for i in selected_idx:
        q = next(q for q in QUADRANTS if quads[q][i])
        csv_lines.append(
            f"{int(traj[i])},{int(pos[i])},{int(prompt[i])},{q},"
            f"{rkl[i]:.6f},{fkl[i]:.6f},{hs[i]:.6f},{ht[i]:.6f}")
    (out_dir / "selected_positions.csv").write_text("\n".join(csv_lines) + "\n")

    # Minimal config for the next training run.
    config = {
        "target_flag": args.target_flag,
        "positions_npz": str(out_dir / "positions_control.npz"),
        "arms": {
            "CTRL-RKL": {
                "model": "ctrl_rkl", "flag": args.flag,
                "loss": "rkl", "quadrant": "MIXED",
            },
            "CTRL-FKL": {
                "model": "ctrl_fkl", "flag": args.flag,
                "loss": "fkl", "quadrant": "MIXED",
            },
        },
    }
    (out_dir / "config_control.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False))

    log(f"wrote {out_dir/'positions_control.npz'}")
    log(f"n_control={int(control.sum())} quadrants="
        f"{summary['quadrant_composition']}")
    log(f"RKL SMD={smd_r:+.4f} FKL SMD={smd_f:+.4f} "
        f"cell|diff|={summary['cell_abs_diff_sum']} "
        f"max={summary['cell_abs_diff_max']}")
    log(f"matched distance median={summary['matched_distance']['median']:.4f} "
        f"p90={summary['matched_distance']['p90']:.4f}")


if __name__ == "__main__":
    main()
