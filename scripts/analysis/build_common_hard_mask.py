#!/usr/bin/env python
"""Positions that are hard to repair under both full-position FKL and t5s5.

Uses the exact same base/FKL-200/t5s5-200 checkpoint log-prob records as
``repair_vs_student_prob.py``.  For every fixed-pool position:

  unsat(arm) = exists a teacher token with p_T > tau_T and p_S(arm) < tau_S

The primary flag (``both_unsat_base_target``) additionally requires the
position to have been deficient at the base student, i.e. unsat(base).  This
is the "两臂共同修不好" cohort from the 2026-11-23 analysis (6,817 positions,
recomputed here as ~6,834 due to top-60 truncation / float differences).

The strict flag (``both_stuck50_base_target``) selects base-target positions
whose per-position FKL relative drop is < 50% under *both* arms (the
"完全没修动" cohort, 2,139 positions in the earlier analysis).

Teacher probabilities come from the teacher top-60 log-probs
(``teacher_allpos_selected64.npz``); student probabilities come from each
checkpoint's union logits minus the full-vocab log-normalizer.  FKL is
computed over the teacher top-60 tokens only (mass median ~1.0), so it is a
top-60 truncation of the full-vocabulary FKL.

Output layout matches the other position masks: traj, pos, flags.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEACHER = REPO / "outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"
BASE = REPO / "outputs/repair_vs_ps_20261120/base_logp/checkpoint_logp.npz"
FKL = REPO / "outputs/fkl_allpos_20261118/train/checkpoint_logp/checkpoint_logp.npz"
T5S5 = REPO / "outputs/dynfkl_t5_s5_T1p1_20261119/train/checkpoint_logp/checkpoint_logp.npz"
OUT = REPO / "outputs/common_hard_fkl_20261125"


def log(msg):
    print(msg, flush=True)


def load_student_ps(path: Path, u_ids: np.ndarray, valid: np.ndarray) -> np.ndarray:
    z = np.load(path, allow_pickle=False)
    if not np.array_equal(z["u_ids"], u_ids):
        raise SystemExit(f"union mismatch: {path}")
    lp = z["s_lp200"].astype(np.float32) - z["lz_full"][:, None]
    return np.where(valid, np.exp(lp), 0.0)


def teacher_ps_on_union(u_ids: np.ndarray, t_ids: np.ndarray,
                        t_lp: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scatter teacher top-60 probabilities into the step-1 union columns."""
    n, k = u_ids.shape
    pt = np.zeros((n, k), dtype=np.float32)
    filled = np.zeros((n, k), dtype=bool)
    for j in range(t_ids.shape[1]):
        idj = t_ids[:, j:j + 1]
        m = (u_ids == idj) & valid
        found = m.any(1)
        col = m.argmax(1)
        rows = np.where(found)[0]
        # guard against duplicate union slots: keep the first assignment
        ok = ~filled[rows, col[rows]]
        rows, col = rows[ok], col[rows][ok]
        pt[rows, col] = np.exp(t_lp[rows, j]).astype(np.float32)
        filled[rows, col] = True
    return pt


def fkl_top60(pt: np.ndarray, ps: np.ndarray, valid: np.ndarray) -> np.ndarray:
    logpt = np.log(np.maximum(pt, 1e-12))
    logps = np.log(np.maximum(ps, 1e-12))
    return np.where(valid, pt * (logpt - logps), 0.0).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--base-logp", default=str(BASE))
    ap.add_argument("--fkl-logp", default=str(FKL))
    ap.add_argument("--t5s5-logp", default=str(T5S5))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tau-teacher", type=float, default=0.05)
    ap.add_argument("--tau-student", type=float, default=0.05)
    ap.add_argument("--min-rel-drop", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t = np.load(args.teacher, allow_pickle=False)
    t_ids = t["ids"].astype(np.int64)
    t_lp = t["logp"].astype(np.float32)
    lengths = t["lengths"].astype(np.int64)
    traj = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    pos = np.concatenate([np.arange(int(n), dtype=np.int32) for n in lengths])

    base = np.load(args.base_logp, allow_pickle=False)
    u_ids = base["u_ids"].astype(np.int64)
    valid = u_ids >= 0
    n = len(u_ids)
    if len(traj) != n:
        raise SystemExit(f"row mismatch: teacher {len(traj)} vs base {n}")

    log("scattering teacher top-60 probs onto the union")
    pt = teacher_ps_on_union(u_ids, t_ids, t_lp, valid)
    tmass = pt.sum(1)
    log(f"teacher top-60 mass: median={np.median(tmass):.6f} "
        f"p01={np.quantile(tmass, 0.01):.6f} min={tmass.min():.6f}")

    ps = {
        "base": load_student_ps(Path(args.base_logp), u_ids, valid),
        "fkl200": load_student_ps(Path(args.fkl_logp), u_ids, valid),
        "t5s5200": load_student_ps(Path(args.t5s5_logp), u_ids, valid),
    }
    unsat = {k: ((pt > args.tau_teacher) & (v < args.tau_student)).any(1)
             for k, v in ps.items()}
    fkl = {k: fkl_top60(pt, v, valid) for k, v in ps.items()}
    rel = {k: (fkl["base"] - fkl[k]) / np.maximum(fkl["base"], 1e-9)
           for k in ("fkl200", "t5s5200")}

    ub = unsat["base"]
    both = unsat["fkl200"] & unsat["t5s5200"]
    primary = ub & both
    strict = ub & (rel["fkl200"] < args.min_rel_drop) & (
        rel["t5s5200"] < args.min_rel_drop)

    np.savez_compressed(
        out / "positions.npz",
        traj=traj, pos=pos,
        both_unsat_base_target=primary,
        both_stuck50_base_target=strict,
        both_unsat=both,
        either_unsat=unsat["fkl200"] | unsat["t5s5200"],
        unsat_base=ub,
        unsat_fkl200=unsat["fkl200"],
        unsat_t5s5200=unsat["t5s5200"],
        fkl_base=fkl["base"].astype(np.float32),
        fkl_fkl200=fkl["fkl200"].astype(np.float32),
        fkl_t5s5200=fkl["t5s5200"].astype(np.float32),
        rel_drop_fkl200=rel["fkl200"].astype(np.float32),
        rel_drop_t5s5200=rel["t5s5200"].astype(np.float32),
        teacher_mass=tmass.astype(np.float32),
    )

    def desc(m):
        return {
            "n": int(m.sum()),
            "frac_pool": float(m.mean()),
            "frac_base_target": float(m.sum() / max(int(ub.sum()), 1)),
            "n_trajectories": int(np.unique(traj[m]).size),
            "fkl_base_mean": float(fkl["base"][m].mean()),
            "fkl_fkl200_mean": float(fkl["fkl200"][m].mean()),
            "fkl_t5s5200_mean": float(fkl["t5s5200"][m].mean()),
            "rel_drop_fkl200_median": float(np.median(rel["fkl200"][m])),
            "rel_drop_t5s5200_median": float(np.median(rel["t5s5200"][m])),
            "still_unsat_fkl200_frac": float(unsat["fkl200"][m].mean()),
            "still_unsat_t5s5200_frac": float(unsat["t5s5200"][m].mean()),
        }

    summary = {
        "source": {
            "teacher": str(args.teacher),
            "base_logp": str(args.base_logp),
            "fkl_logp": str(args.fkl_logp),
            "t5s5_logp": str(args.t5s5_logp),
        },
        "definition": {
            "unsat": f"exists teacher top-60 token with p_T>{args.tau_teacher} "
                     f"and p_S<{args.tau_student}",
            "primary": "unsat(base) & unsat(fkl200) & unsat(t5s5200)",
            "strict": f"unsat(base) & rel_fkl_drop<{args.min_rel_drop} "
                      f"under both arms",
            "fkl": "top-60 teacher truncation",
        },
        "n_all": int(n),
        "n_base_target": int(ub.sum()),
        "counts": {
            "unsat_base": int(ub.sum()),
            "unsat_fkl200": int(unsat["fkl200"].sum()),
            "unsat_t5s5200": int(unsat["t5s5200"].sum()),
            "both_unsat": int(both.sum()),
            "either_unsat": int((unsat["fkl200"] | unsat["t5s5200"]).sum()),
            "both_unsat_base_target": int(primary.sum()),
            "both_stuck50_base_target": int(strict.sum()),
        },
        "primary": desc(primary),
        "strict": desc(strict),
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    log(f"wrote {out}/positions.npz, summary.json")


if __name__ == "__main__":
    main()
