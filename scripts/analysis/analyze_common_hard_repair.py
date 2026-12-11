#!/usr/bin/env python
"""Did targeted FKL repair the positions that both FKL-200 and t5s5-200 missed?

Loads checkpoint log-prob records (record_checkpoint_union_logp_cpu.py output)
for the base student, the two reference arms, and the new repair arm, all on
the same step-1 union.  For the ``both_unsat_base_target`` cohort it reports:

  * still-unsatisfied fraction (exists p_T>tau_T with p_S<tau_S),
  * FKL (teacher top-60 truncation) and its relative drop vs base,
  * uncovered teacher mass  sum_{p_T>tau_T, p_S<tau_S} p_T,
  * number of uncovered high-teacher-probability tokens per position.

It also splits the cohort by whether each reference arm had already moved the
position's FKL by >= 50% (``strict`` = both arms failed to move it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEACHER = REPO / "outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"


def log(msg):
    print(msg, flush=True)


def teacher_ps_on_union(u_ids, t_ids, t_lp, valid):
    n, k = u_ids.shape
    pt = np.zeros((n, k), dtype=np.float32)
    filled = np.zeros((n, k), dtype=bool)
    for j in range(t_ids.shape[1]):
        m = (u_ids == t_ids[:, j:j + 1]) & valid
        found = m.any(1)
        col = m.argmax(1)
        rows = np.where(found)[0]
        ok = ~filled[rows, col[rows]]
        rows, col = rows[ok], col[rows][ok]
        pt[rows, col] = np.exp(t_lp[rows, j]).astype(np.float32)
        filled[rows, col] = True
    return pt


def load_ps(path, u_ids, valid, rows, n_full):
    z = np.load(path, allow_pickle=False)
    z_u = z["u_ids"]
    z_lp = z["s_lp200"]
    z_lz = z["lz_full"]
    if len(z_u) == n_full:
        z_u, z_lp, z_lz = z_u[rows], z_lp[rows], z_lz[rows]
    elif len(z_u) != len(rows):
        raise SystemExit(f"record rows {len(z_u)} != cohort {len(rows)}: {path}")
    if not np.array_equal(z_u, u_ids):
        raise SystemExit(f"union mismatch: {path}")
    lp = z_lp.astype(np.float32) - z_lz[:, None]
    return np.where(valid, np.exp(lp), 0.0)


def metrics(pt, ps, valid, tau_t, tau_s):
    high = (pt > tau_t) & valid
    low = ps < tau_s
    unc_tok = high & low
    fkl = np.where(valid, pt * (np.log(np.maximum(pt, 1e-12))
                                - np.log(np.maximum(ps, 1e-12))), 0.0).sum(1)
    return {
        "unsat": unc_tok.any(1),
        "unc_mass": (pt * unc_tok).sum(1),
        "n_unc": unc_tok.sum(1),
        "fkl": fkl,
        "ps_high_min": np.where(high, ps, np.inf).min(1),
        "pt_high_mass": (pt * high).sum(1),
    }


def summarize(name, m, rec, base_fkl, tau_t, tau_s):
    sel = m
    n = int(sel.sum())
    if n == 0:
        return {"name": name, "n": 0}
    rel = (base_fkl[sel] - rec["fkl"][sel]) / np.maximum(base_fkl[sel], 1e-9)
    return {
        "name": name, "n": n,
        "unsat_n": int(rec["unsat"][sel].sum()),
        "unsat_frac": float(rec["unsat"][sel].mean()),
        "fkl_mean": float(rec["fkl"][sel].mean()),
        "fkl_median": float(np.median(rec["fkl"][sel])),
        "rel_drop_mean": float(rel.mean()),
        "rel_drop_median": float(np.median(rel)),
        "unc_mass_mean": float(rec["unc_mass"][sel].mean()),
        "unc_mass_median": float(np.median(rec["unc_mass"][sel])),
        "n_unc_mean": float(rec["n_unc"][sel].mean()),
        "n_unc_median": float(np.median(rec["n_unc"][sel])),
        "n_unc_ge1_frac": float((rec["n_unc"][sel] >= 1).mean()),
        "ps_high_min_median": float(np.median(rec["ps_high_min"][sel])),
        "pt_high_mass_mean": float(rec["pt_high_mass"][sel].mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--flag", default="both_unsat_base_target")
    ap.add_argument("--strict-flag", default="both_stuck50_base_target")
    ap.add_argument("--records", nargs="+", required=True,
                    help="name=path checkpoint_logp.npz pairs; must include "
                         "base=<...>")
    ap.add_argument("--tau-teacher", type=float, default=0.05)
    ap.add_argument("--tau-student", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t = np.load(args.teacher, allow_pickle=False)
    t_ids = t["ids"].astype(np.int64)
    t_lp = t["logp"].astype(np.float32)
    lengths = t["lengths"].astype(np.int64)
    traj = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    pos = np.concatenate([np.arange(int(n), dtype=np.int32) for n in lengths])

    pz = np.load(args.positions_npz)
    cohort = pz[args.flag].astype(bool)
    strict = pz[args.strict_flag].astype(bool) if args.strict_flag in pz.files else None
    rows = np.where(cohort)[0]
    log(f"cohort={len(rows)} strict={int(strict.sum()) if strict is not None else 'n/a'}")

    specs = [s.split("=", 1) for s in args.records]
    base_spec = [p for n, p in specs if n == "base"]
    if not base_spec:
        raise SystemExit("records must include base=<path>")
    base_z = np.load(base_spec[0], allow_pickle=False)
    u_ids = base_z["u_ids"].astype(np.int64)
    if len(u_ids) == len(cohort):
        u_ids = u_ids[rows]
    elif len(u_ids) != len(rows):
        raise SystemExit(f"record rows {len(u_ids)} != positions {len(cohort)}")
    valid = u_ids >= 0
    log("scattering teacher top-60 probs onto the union")
    pt = teacher_ps_on_union(u_ids, t_ids[rows], t_lp[rows], valid)

    recs = {}
    for name, path in specs:
        ps = load_ps(path, u_ids, valid, rows, len(cohort))
        recs[name] = metrics(pt, ps, valid, args.tau_teacher, args.tau_student)
        log(f"{name}: unsat={int(recs[name]['unsat'].sum())}/{len(rows)} "
            f"fkl={recs[name]['fkl'].mean():.5f}")
    base_fkl = recs["base"]["fkl"]

    masks = {"all_cohort": np.ones(len(rows), dtype=bool)}
    if strict is not None:
        masks["strict_both_stuck50"] = strict[rows]
    # reference-arm failure splits
    for arm in ("fkl200", "t5s5200"):
        if arm in recs:
            rel = (base_fkl - recs[arm]["fkl"]) / np.maximum(base_fkl, 1e-9)
            masks[f"{arm}_rel_drop_lt50"] = rel < 0.5
            masks[f"{arm}_still_unsat"] = recs[arm]["unsat"]

    summary = {
        "cohort_flag": args.flag,
        "n_cohort": int(len(rows)),
        "tau_teacher": args.tau_teacher,
        "tau_student": args.tau_student,
        "records": [n for n, _ in specs],
        "by_arm": {},
        "by_subset": {},
    }
    for name, rec in recs.items():
        summary["by_arm"][name] = summarize(
            name, np.ones(len(rows), bool), rec, base_fkl,
            args.tau_teacher, args.tau_student)
    for mname, m in masks.items():
        summary["by_subset"][mname] = {
            name: summarize(name, m, rec, base_fkl,
                            args.tau_teacher, args.tau_student)
            for name, rec in recs.items()
        }
    (out / "repair_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    # compact table
    print(f"\n=== cohort {len(rows)} positions ===")
    hdr = (f"{'arm':10s} {'unsat':>7s} {'unsat%':>7s} {'fkl':>8s} "
           f"{'reldrop':>8s} {'uncmass':>8s} {'n_unc':>6s} {'pSmin':>7s}")
    print(hdr)
    for name, r in summary["by_arm"].items():
        print(f"{name:10s} {r['unsat_n']:7d} {100*r['unsat_frac']:6.2f}% "
              f"{r['fkl_mean']:8.4f} {r['rel_drop_median']:8.3f} "
              f"{r['unc_mass_median']:8.4f} {r['n_unc_median']:6.1f} "
              f"{r['ps_high_min_median']:7.4f}")
    for mname in masks:
        if mname == "all_cohort":
            continue
        print(f"\n-- subset {mname} (n={int(masks[mname].sum())}) --")
        for name, r in summary["by_subset"][mname].items():
            if r["n"] == 0:
                continue
            print(f"{name:10s} {r['unsat_n']:7d} {100*r['unsat_frac']:6.2f}% "
                  f"{r['fkl_mean']:8.4f} {r['rel_drop_median']:8.3f} "
                  f"{r['unc_mass_median']:8.4f} {r['n_unc_median']:6.1f} "
                  f"{r['ps_high_min_median']:7.4f}")
    log(f"wrote {out}/repair_summary.json")


if __name__ == "__main__":
    main()
