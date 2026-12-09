#!/usr/bin/env python
"""Compare the 84,730 always-RKL positions between the selective-FKL run and
the full-RKL 500-step reference.

Both runs use the same 64 fixed trajectories, seed, batch size, optimizer and
step count; the only difference is that the selective-FKL run replaces RKL
with dynamic FKL on 2,073 "FKL-effective" positions.

Per position the recorded npz contains the union of student/teacher top-60
token ids and both log-probabilities.  All quantities below are computed on
that union (renormalised per row), which reproduces the full-vocabulary
metrics.jsonl to ~1e-3.

Rows of different npz files are in different orders (the 64 trajectories are
reshuffled every step), so everything is mapped to a canonical
(trajectory, position) order before comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NEW = REPO / "outputs/long_run_20261115/static_rkl_dynamic_fkl"
REF = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/long_run_20261115/static_rkl_vs_allrkl"


def kl_rows(d: dict, direction: str) -> np.ndarray:
    u = d["u_ids"]
    s = d["u_s_logp"].astype(np.float32)
    t = d["u_t_logp"].astype(np.float32)
    valid = u >= 0
    s = np.where(valid, s, -np.inf)
    t = np.where(valid, t, -np.inf)
    lz_s = np.logaddexp.reduce(s, axis=1)
    lz_t = np.logaddexp.reduce(t, axis=1)
    logp = s - lz_s[:, None]
    logq = t - lz_t[:, None]
    if direction == "rkl":
        return np.where(valid, np.exp(logp) * (logp - logq), 0.0).sum(1)
    return np.where(valid, np.exp(logq) * (logq - logp), 0.0).sum(1)


def canonical_order(d: dict, coff: np.ndarray) -> np.ndarray:
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n) for n in lens])
    return coff[rt] + rp


def to_canon(d: dict, arr: np.ndarray, coff: np.ndarray) -> np.ndarray:
    order = canonical_order(d, coff)
    out = np.empty(len(arr), dtype=arr.dtype)
    out[order] = arr
    return out


def load_step(path: Path, coff: np.ndarray):
    d = dict(np.load(path, allow_pickle=False))
    rkl = to_canon(d, kl_rows(d, "rkl"), coff)
    fkl = to_canon(d, kl_rows(d, "fkl"), coff)
    active = to_canon(d, d["selected_mask_all"].astype(np.float32), coff) > 0.5
    return rkl, fkl, active, d


def summarize(x: np.ndarray) -> dict:
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
        "frac_pos": float(np.mean(x > 0)),
        "frac_abs_gt_1e-3": float(np.mean(np.abs(x) > 1e-3)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(NEW))
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    new_dir, ref_dir, out = Path(args.new), Path(args.ref), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    steps = sorted(int(p.stem.split("_")[1]) for p in new_dir.glob("step_*.npz"))
    assert steps, "no step npz found"

    # canonical lengths / offsets from the data itself (step 1 has all 64 traj)
    d1 = dict(np.load(new_dir / f"step_{steps[0]:04d}.npz",
                      allow_pickle=False))
    lens = np.zeros(64, dtype=int)
    lens[d1["traj_indices_all"]] = np.diff(d1["offsets_all"])
    coff = np.concatenate([[0], np.cumsum(lens)])

    az = np.load(new_dir / "fkl_effective_positions.npz")
    allowed = np.zeros(int(coff[-1]), dtype=bool)
    allowed[coff[az["traj"]] + az["pos"]] = az["fkl_effective"].astype(bool)
    static = ~allowed

    # validate union estimator against metrics.jsonl
    val = []
    new_metrics = {m["step"]: m for m in map(json.loads,
                   open(new_dir / "metrics.jsonl"))}
    ref_metrics = {m["step"]: m for m in map(json.loads,
                   open(ref_dir / "metrics.jsonl"))}
    for s in [steps[0], 96, 192, 288, 384, 500]:
        if s not in steps:
            continue
        rn, fn, _, _ = load_step(new_dir / f"step_{s:04d}.npz", coff)
        rr, fr, _, _ = load_step(ref_dir / f"step_{s:04d}.npz", coff)
        val.append({
            "step": s,
            "new_rkl_union": float(rn.mean()),
            "new_rkl_metrics": float(new_metrics[s]["mean_rkl"]),
            "ref_rkl_union": float(rr.mean()),
            "ref_rkl_metrics": float(ref_metrics[s]["mean_rkl"]),
            "new_fkl_union": float(fn.mean()),
            "new_fkl_metrics": float(new_metrics[s]["mean_fkl"]),
            "ref_fkl_union": float(fr.mean()),
            "ref_fkl_metrics": float(ref_metrics[s]["mean_fkl"]),
        })

    # per-step trajectories
    rows = []
    base = None
    for s in steps:
        rn, fn, act, _ = load_step(new_dir / f"step_{s:04d}.npz", coff)
        rr, fr, _, _ = load_step(ref_dir / f"step_{s:04d}.npz", coff)
        if base is None:
            base = (rn - rr, fn - fr)
        dr, df = rn - rr, fn - fr
        did_r = dr - base[0]
        did_f = df - base[1]
        rows.append({
            "step": s,
            "n_active": int(act.sum()),
            "static": {
                "rkl_new": float(rn[static].mean()),
                "rkl_ref": float(rr[static].mean()),
                "drkl": float(dr[static].mean()),
                "did_rkl": float(did_r[static].mean()),
                "dfkl": float(df[static].mean()),
                "did_fkl": float(did_f[static].mean()),
            },
            "allowed": {
                "rkl_new": float(rn[allowed].mean()),
                "rkl_ref": float(rr[allowed].mean()),
                "drkl": float(dr[allowed].mean()),
                "did_rkl": float(did_r[allowed].mean()),
                "dfkl": float(df[allowed].mean()),
                "did_fkl": float(did_f[allowed].mean()),
            },
            "overall": {
                "rkl_new": float(rn.mean()),
                "rkl_ref": float(rr.mean()),
                "drkl": float(dr.mean()),
                "dfkl": float(df.mean()),
            },
        })
        del rn, fn, rr, fr, act, dr, df, did_r, did_f

    # detailed step-1 / step-500 per-position table
    s1, s5 = steps[0], steps[-1]
    r1n, f1n, _, _ = load_step(new_dir / f"step_{s1:04d}.npz", coff)
    r1r, f1r, _, _ = load_step(ref_dir / f"step_{s1:04d}.npz", coff)
    r5n, f5n, act5, _ = load_step(new_dir / f"step_{s5:04d}.npz", coff)
    r5r, f5r, _, _ = load_step(ref_dir / f"step_{s5:04d}.npz", coff)

    d1r, d5r = r1n - r1r, r5n - r5r
    did_r = d5r - d1r
    d1f, d5f = f1n - f1r, f5n - f5r
    did_f = d5f - d1f

    # per-position table in canonical order
    traj_of = np.repeat(np.arange(64), lens)
    pos_of = np.concatenate([np.arange(n) for n in lens])
    active5 = act5 & allowed
    inactive5 = allowed & ~act5

    groups = {
        "static": static,
        "allowed": allowed,
        "allowed_active": active5,
        "allowed_inactive": inactive5,
    }
    detail = {}
    for name, m in groups.items():
        detail[name] = {
            "n": int(m.sum()),
            "rkl_new_500": float(r5n[m].mean()),
            "rkl_ref_500": float(r5r[m].mean()),
            "rkl_new_1": float(r1n[m].mean()),
            "rkl_ref_1": float(r1r[m].mean()),
            "drkl_500": summarize(d5r[m]),
            "did_rkl": summarize(did_r[m]),
            "dfkl_500": summarize(d5f[m]),
            "did_fkl": summarize(did_f[m]),
            # relative changes
            "rkl_rel_500": float((r5n[m].mean() - r5r[m].mean())
                                 / r5r[m].mean()),
            "fkl_rel_500": float((f5n[m].mean() - f5r[m].mean())
                                 / f5r[m].mean()),
        }

    # per-trajectory robustness for static positions
    per_traj = []
    for t in range(64):
        m = static & (traj_of == t)
        per_traj.append({
            "traj": t,
            "n": int(m.sum()),
            "drkl": float(d5r[m].mean()),
            "did_rkl": float(did_r[m].mean()),
            "dfkl": float(d5f[m].mean()),
            "did_fkl": float(did_f[m].mean()),
        })
    tr_did_r = np.array([x["did_rkl"] for x in per_traj])
    tr_did_f = np.array([x["did_fkl"] for x in per_traj])

    # distance to nearest allowed position, within the same trajectory
    dist = np.full(len(allowed), -1, dtype=int)
    for t in range(64):
        lo, hi = coff[t], coff[t + 1]
        ap = np.where(allowed[lo:hi])[0]
        idx = np.arange(hi - lo)
        if len(ap) == 0:
            dist[lo:hi] = 9999
            continue
        nearest = ap[np.abs(idx[:, None] - ap[None, :]).argmin(1)]
        dist[lo:hi] = np.abs(idx - nearest)
    bins = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63),
            (64, 10**9)]
    dist_rows = []
    for a, b in bins:
        m = static & (dist >= a) & (dist <= b)
        if m.sum() == 0:
            continue
        dist_rows.append({
            "lo": a, "hi": b, "n": int(m.sum()),
            "drkl": float(d5r[m].mean()), "did_rkl": float(did_r[m].mean()),
            "dfkl": float(d5f[m].mean()),
        })

    # breakdown of static positions by initial RKL / FKL quartile
    q_rows = []
    for tag, x in [("rkl1", r1r), ("fkl1", f1r)]:
        qs = np.quantile(x[static], [0.0, 0.25, 0.5, 0.75, 1.0])
        for i in range(4):
            if i < 3:
                m = static & (x >= qs[i]) & (x < qs[i + 1])
            else:
                m = static & (x >= qs[i]) & (x <= qs[i + 1])
            q_rows.append({
                "quantity": tag, "bin": i, "lo": float(qs[i]),
                "hi": float(qs[i + 1]), "n": int(m.sum()),
                "drkl": float(d5r[m].mean()),
                "did_rkl": float(did_r[m].mean()),
                "dfkl": float(d5f[m].mean()),
            })

    # contribution of each group to the overall step-500 RKL delta
    overall_d = float(r5n.mean() - r5r.mean())
    contrib = {
        "overall_drkl": overall_d,
        "static_share": float(static.mean() * (d5r[static].mean())
                              / overall_d),
        "allowed_share": float(allowed.mean() * (d5r[allowed].mean())
                               / overall_d),
        "static_term": float(static.mean() * d5r[static].mean()),
        "allowed_term": float(allowed.mean() * d5r[allowed].mean()),
    }

    # save
    with open(out / "summary.json", "w") as f:
        json.dump({
            "steps": rows,
            "detail_step1_step500": detail,
            "validation": val,
            "per_traj_static": per_traj,
            "distance_to_allowed": dist_rows,
            "initial_quantiles": q_rows,
            "contribution": contrib,
            "n_allowed": int(allowed.sum()),
            "n_static": int(static.sum()),
            "step_first": s1, "step_last": s5,
        }, f, indent=2)

    # compact CSV for the trajectory
    with open(out / "group_trajectory.csv", "w") as f:
        f.write("step,n_active,static_rkl_new,static_rkl_ref,static_drkl,"
                "static_did_rkl,static_dfkl,allowed_rkl_new,allowed_rkl_ref,"
                "allowed_drkl,allowed_did_rkl,allowed_dfkl,overall_drkl\n")
        for r in rows:
            f.write(f"{r['step']},{r['n_active']},"
                    f"{r['static']['rkl_new']:.8f},{r['static']['rkl_ref']:.8f},"
                    f"{r['static']['drkl']:.8f},{r['static']['did_rkl']:.8f},"
                    f"{r['static']['dfkl']:.8f},"
                    f"{r['allowed']['rkl_new']:.8f},{r['allowed']['rkl_ref']:.8f},"
                    f"{r['allowed']['drkl']:.8f},"
                    f"{r['allowed']['did_rkl']:.8f},"
                    f"{r['allowed']['dfkl']:.8f},{r['overall']['drkl']:.8f}\n")

    # print a compact console summary
    def pct(x, base):
        return 100.0 * x / base if base else float("nan")

    st = detail["static"]
    al = detail["allowed"]
    print(f"steps {s1}..{s5}, n_static={static.sum()}, n_allowed={allowed.sum()}")
    print("validation (union vs metrics):")
    for v in val:
        print(f"  step {v['step']:3d} RKL new {v['new_rkl_union']:.6f}/"
              f"{v['new_rkl_metrics']:.6f} ref {v['ref_rkl_union']:.6f}/"
              f"{v['ref_rkl_metrics']:.6f}")
    print("step 500 static: dRKL %+.5f (DiD %+.5f, rel %+.2f%%), "
          "dFKL %+.5f (rel %+.2f%%)" % (
              st["drkl_500"]["mean"], st["did_rkl"]["mean"],
              100 * st["rkl_rel_500"], st["dfkl_500"]["mean"],
              100 * st["fkl_rel_500"]))
    print("step 500 allowed: dRKL %+.5f (DiD %+.5f, rel %+.2f%%), "
          "dFKL %+.5f (rel %+.2f%%)" % (
              al["drkl_500"]["mean"], al["did_rkl"]["mean"],
              100 * al["rkl_rel_500"], al["dfkl_500"]["mean"],
              100 * al["fkl_rel_500"]))
    print("per-trajectory static DiD: mean %+.5f, sem %.5f, %d/64 > 0" % (
        tr_did_r.mean(), tr_did_r.std(ddof=1) / np.sqrt(64),
        int((tr_did_r > 0).sum())))
    print("contribution:", {k: round(v, 4) for k, v in contrib.items()})
    print(f"wrote {out}/summary.json and group_trajectory.csv")


if __name__ == "__main__":
    main()
