#!/usr/bin/env python
"""Track the base student's top-1 token through full-RKL training.

Question: at positions where the base student puts a high probability on a
token that the teacher assigns a low probability, what happens to that
token's student probability over 500 steps of full-position RKL?  Split by
whether the student supports the teacher's top-1 token (p_S(top1_T) > 1%).

Data: ``outputs/long_run_20261112/rkl/step_*.npz`` (full-RKL, 64 fixed
trajectories, union of student top-60 and teacher top-60 recorded at step 1
and every 8 steps through step 500, with both models' log-probs on the union).

Target token per position = the base student's top-1 token (s1).  A position
enters the primary set when p_S(s1) >= 0.5 and p_T(s1) <= 0.01.  The teacher
top-1 token t1 is fixed (teacher does not change); support = p_S(t1) > 0.01
at base.

If s1 leaves the union at a later step it is outside the student top-60, and
we record the 60th-largest union probability as an upper bound instead of the
exact value (``present=0``).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "outputs/long_run_20261112/rkl"
OUT_DIR = REPO_ROOT / "outputs/long_run_20261112/top1_suppression_by_support"
TAU = 0.01


def log(msg):
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_union(path):
    z = np.load(path)
    ids = z["u_ids"].astype(np.int32)
    valid = ids >= 0
    ps = np.exp(z["u_s_logp"].astype(np.float32)) * valid
    pt = np.exp(z["u_t_logp"].astype(np.float32)) * valid
    return z, ids, valid, ps, pt


def reorder_blocks(z, base_off, arr):
    """Reorder a per-position array from step-file block order to base order."""
    out = np.empty_like(arr)
    for j, (pi, rr) in enumerate(zip(z["traj_indices"], z["lengths"])):
        a = int(z["offsets"][j])
        b = a + int(rr)
        c = int(base_off[int(pi)])
        out[c:c + int(rr)] = arr[a:b]
    return out


def gather_ids(ids, valid, probs, target_ids):
    """Probabilities of target_ids at each row; NaN where absent."""
    hit = (ids == target_ids[:, None]) & valid
    present = hit.any(1)
    idx = hit.argmax(1)
    rows = np.arange(len(target_ids))
    return np.where(present, probs[rows, idx], np.nan), present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(RUN_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--p-s-min", type=float, default=0.5)
    ap.add_argument("--p-t-max", type=float, default=0.01)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(Path(args.run_dir) / "step_*.npz")))
    steps = [int(Path(f).stem.split("_")[1]) for f in files]
    log(f"{len(files)} step files: {steps[0]}..{steps[-1]}")

    z0, ids0, valid0, ps0, pt0 = load_union(files[0])
    n = len(ids0)
    base_off = np.zeros(64, dtype=np.int64)
    base_len = np.zeros(64, dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z0["traj_indices"], z0["lengths"])):
        base_off[int(pi)] = int(z0["offsets"][j])
        base_len[int(pi)] = int(rr)
    rows = np.arange(n)

    s_idx = ps0.argmax(1)
    s1_id = ids0[rows, s_idx]
    p_s1 = ps0[rows, s_idx]
    p_t_s1 = pt0[rows, s_idx]
    t_idx = pt0.argmax(1)
    t1_id = ids0[rows, t_idx]
    p_t_t1 = pt0[rows, t_idx]
    p_s_t1 = ps0[rows, t_idx]
    support = p_s_t1 > args.tau

    # Analysis pool: enough positions to cover all threshold variants.
    pool = (p_s1 >= args.p_s_min) & (p_t_s1 <= 0.1)
    sel = np.flatnonzero(pool)
    log(f"pool (p_s>= {args.p_s_min}, p_t<=0.1): {pool.sum()} positions")
    target_ids = s1_id[sel]
    t1_ids = t1_id[sel]
    support_sel = support[sel]
    p_s1_sel = p_s1[sel]
    p_t_s1_sel = p_t_s1[sel]
    p_s_t1_sel = p_s_t1[sel]
    p_t_t1_sel = p_t_t1[sel]

    records = {
        "p_s_target": np.full((len(files), len(sel)), np.nan, dtype=np.float32),
        "present": np.zeros((len(files), len(sel)), dtype=bool),
        "upper_bound": np.zeros((len(files), len(sel)), dtype=np.float32),
        "p_s_t1": np.full((len(files), len(sel)), np.nan, dtype=np.float32),
        "present_t1": np.zeros((len(files), len(sel)), dtype=bool),
        "top1_is_target": np.zeros((len(files), len(sel)), dtype=bool),
    }

    for k, f in enumerate(files):
        z, ids, valid, ps, pt = load_union(f)
        assert len(z["traj_indices"]) == 64
        ids_c = reorder_blocks(z, base_off, ids)
        ps_c = reorder_blocks(z, base_off, ps)
        valid_c = ids_c >= 0
        sub_ids = ids_c[sel]
        sub_ps = ps_c[sel]
        sub_valid = valid_c[sel]
        p_tgt, present = gather_ids(sub_ids, sub_valid, sub_ps, target_ids)
        records["p_s_target"][k] = p_tgt
        records["present"][k] = present
        # 60th largest union probability = upper bound if the token is absent.
        records["upper_bound"][k] = np.partition(sub_ps, -60, axis=1)[:, -60]
        p_t1, present_t1 = gather_ids(sub_ids, sub_valid, sub_ps, t1_ids)
        records["p_s_t1"][k] = p_t1
        records["present_t1"][k] = present_t1
        top_idx = sub_ps.argmax(1)
        top_ids = sub_ids[np.arange(len(sel)), top_idx]
        records["top1_is_target"][k] = present & (top_ids == target_ids)
        if k % 8 == 0:
            log(f"step {steps[k]}: present={present.mean():.3f} "
                f"p_target(median)={np.nanmedian(p_tgt):.4f}")

    np.savez_compressed(
        out_dir / "tracking.npz", steps=np.asarray(steps),
        p_s1=p_s1_sel, p_t_s1=p_t_s1_sel, p_s_t1_base=p_s_t1_sel,
        p_t_t1=p_t_t1_sel, support=support_sel,
        **records,
    )

    def summarize(mask, name, out):
        npos = int(mask.sum())
        if npos == 0:
            return
        p_tgt = records["p_s_target"][:, mask]
        pres = records["present"][:, mask]
        ub = records["upper_bound"][:, mask]
        p_t1 = records["p_s_t1"][:, mask]
        top = records["top1_is_target"][:, mask]
        base = p_s1_sel[mask]

        def at(step):
            k = int(np.argmin(np.abs(np.asarray(steps) - step)))
            v = p_tgt[k]
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
            mean = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            return k, med, mean

        curve = []
        for s in [1, 8, 16, 32, 64, 128, 200, 256, 320, 400, 500]:
            k, med, mean = at(s)
            curve.append({
                "step": steps[k],
                "median_p_s_target": med,
                "mean_p_s_target": mean,
                "present_frac": float(pres[k].mean()),
                "top1_is_target_frac": float(top[k].mean()),
                "median_p_s_t1": float(np.nanmedian(p_t1[k]))
                if np.isfinite(p_t1[k]).any() else float("nan"),
            })
        kfin = len(steps) - 1
        fin = p_tgt[kfin]
        exact = np.isfinite(fin)
        rel = 1 - fin[exact] / base[exact]
        below_1pct = (exact & (fin < 0.01)).mean()
        below_01pct = (exact & (fin < 0.001)).mean()
        absent = (~pres[kfin]).mean()
        out[name] = {
            "n": npos,
            "base_median_p_s_target": float(np.median(base)),
            "base_median_p_t_target": float(np.median(p_t_s1_sel[mask])),
            "base_median_p_s_t1": float(np.median(p_s_t1_sel[mask])),
            "final": {
                "median_p_s_target_present": float(np.nanmedian(fin)),
                "mean_p_s_target_present": float(np.nanmean(fin)),
                "present_frac": float(pres[kfin].mean()),
                "absent_frac": float(absent),
                "median_relative_drop_present": float(np.median(rel)),
                "share_p_s_target_lt_1pct_present": float(below_1pct),
                "share_p_s_target_lt_0.1pct_present": float(below_01pct),
                "median_upper_bound_absent": float(
                    np.median(ub[kfin][~pres[kfin]]))
                if (~pres[kfin]).any() else float("nan"),
                "top1_is_target_frac": float(top[kfin].mean()),
                "median_p_s_t1": float(np.nanmedian(p_t1[kfin]))
                if np.isfinite(p_t1[kfin]).any() else float("nan"),
            },
            "curve": curve,
        }

    analysis = {
        "run_dir": str(Path(args.run_dir).resolve()),
        "steps": steps,
        "target": "base student top-1 token",
        "support_definition": f"p_S(base teacher top-1) > {args.tau:g}",
        "definitions": {},
    }
    defs = {
        "A_pS0.5_pT0.01": (p_s1_sel >= 0.5) & (p_t_s1_sel <= 0.01),
        "B_pS0.5_pT0.1": (p_s1_sel >= 0.5) & (p_t_s1_sel <= 0.1),
        "C_pS0.9_pT0.01": (p_s1_sel >= 0.9) & (p_t_s1_sel <= 0.01),
        "D_pS0.9_pT0.1": (p_s1_sel >= 0.9) & (p_t_s1_sel <= 0.1),
    }
    for dname, dm in defs.items():
        entry = {"n": int(dm.sum()), "groups": {}}
        for gname, gm in [("support", dm & support_sel),
                          ("no_support", dm & ~support_sel)]:
            summarize(gm, gname, entry["groups"])
        analysis["definitions"][dname] = entry

    # Stratified by base p_s(target) to control the mechanical coupling:
    # a very high base probability leaves less room for the teacher top-1.
    bins = [(0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.0001)]
    strata = {}
    for lo, hi in bins:
        bm = (p_s1_sel >= lo) & (p_s1_sel < hi) & (p_t_s1_sel <= 0.1)
        if bm.sum() == 0:
            continue
        entry = {"n": int(bm.sum()), "groups": {}}
        for gname, gm in [("support", bm & support_sel),
                          ("no_support", bm & ~support_sel)]:
            summarize(gm, gname, entry["groups"])
        strata[f"p_s_base[{lo},{hi})"] = entry
    analysis["strata_p_s_base"] = strata

    with open(out_dir / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    print(json.dumps({k: v["n"] for k, v in analysis["definitions"].items()},
                     indent=2))
    print("wrote", out_dir)
    for dname, d in analysis["definitions"].items():
        print(f"\n=== {dname} (n={d['n']})")
        for gname, g in d["groups"].items():
            if not g:
                continue
            fin = g["final"]
            print(f"  {gname}: n={g['n']} base pS={g['base_median_p_s_target']:.3f} "
                  f"pT={g['base_median_p_t_target']:.4f} "
                  f"final pS={fin['median_p_s_target_present']:.4f} "
                  f"present={fin['present_frac']:.3f} "
                  f"relDrop={fin['median_relative_drop_present']:.3f} "
                  f"<1%={fin['share_p_s_target_lt_1pct_present']:.3f} "
                  f"top1hold={fin['top1_is_target_frac']:.3f}")


if __name__ == "__main__":
    main()
