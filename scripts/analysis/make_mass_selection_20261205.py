#!/usr/bin/env python
"""Build mass-selected training positions for the 2x2 mass-select experiment.

Source of conflict mass: outputs/logit_conflict_full_20261205/<spec>/positions.csv
(rkl1>0.2 design caliber, full quadrants; specs deduped by coverage priority).
Positions are mapped back to the 86,803-row pool in
tasks/sum_rkl_fkl_20261203/positions_mixed.npz.

Arms (tasks/mass_select_20261205/):
  mass_hi_760  per-quadrant top <=190 by conflict_mass_ps (desc)
  mass_lo_760  per (quadrant, top1match, trained) stratum-matched sample from
               conflict_mass_ps < 0.01, same stratum counts as hi

Quadrant definition = design caliber: (H_S>1 / H_T>1) & rkl1>0.2.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/logit_conflict_full_20261205"
PROBE_SPECS = ["p2_hh_all", "p2_ll_all", "p0_lh", "p2_hl", "p1_hh"]
MIXED = REPO / "tasks/sum_rkl_fkl_20261203/positions_mixed.npz"
FEAT = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"
OUT = REPO / "tasks/mass_select_20261205"
SEED = 20261205
PER_QUAD = 190
LO_MASS = 0.01


def main():
    with np.load(MIXED) as d:
        pool = {k: d[k].copy() for k in d.files}
    with np.load(FEAT) as d:
        feat = {k: d[k].copy() for k in d.files}
    assert np.array_equal(pool["traj"], feat["traj"]) and \
        np.array_equal(pool["pos"], feat["pos"])

    n = len(pool["traj"])
    idx_of = {(int(t), int(p)): i for i, (t, p) in
              enumerate(zip(pool["traj"], pool["pos"]))}

    # merge probe positions (later specs in the list lose to earlier ones)
    mass = np.full(n, np.nan)
    rows_seen = {}
    for spec in PROBE_SPECS:
        f = ROOT / spec / "positions.csv"
        if not f.exists():
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = (int(r["traj"]), int(r["pos"]))
                i = idx_of.get(key)
                if i is not None and key not in rows_seen:
                    rows_seen[key] = spec
                    mass[i] = float(r["conflict_mass_ps"])
    ok = ~np.isnan(mass)
    print(f"probe coverage: {ok.sum()}/{n} pool positions "
          f"({100 * ok.mean():.1f}%)")

    hs, ht, r1 = pool["hs"], pool["ht"], pool["rkl1"]
    match = feat["top1match_base"].astype(bool)
    trained = pool["mix_common_760"].astype(bool)
    sh, th = hs > 1.0, ht > 1.0
    floor = r1 > 0.2
    quads = {
        "HH": sh & th & floor, "HL": sh & ~th & floor,
        "LH": ~sh & th & floor, "LL": ~sh & ~th & floor,
    }

    rng = random.Random(SEED)
    hi = np.zeros(n, dtype=bool)
    lo = np.zeros(n, dtype=bool)
    comp = []
    for qname, qmask in quads.items():
        cand = np.flatnonzero(qmask & ok)
        cand = cand[np.argsort(-mass[cand], kind="stable")]
        take = cand[:PER_QUAD]
        hi[take] = True

        # stratum composition of hi within this quadrant
        need = defaultdict(int)
        for i in take:
            need[(bool(match[i]), bool(trained[i]))] += 1
        for m in (True, False):
            for grp in (True, False):
                k = need[(m, grp)]
                if k == 0:
                    continue
                elig = np.flatnonzero(
                    qmask & ok & (mass < LO_MASS) &
                    (match == m) & (trained == grp))
                elig = [i for i in elig if not hi[i]]
                pick = rng.sample(elig, min(k, len(elig)))
                lo[pick] = True
        comp.append({
            "quadrant": qname, "hi_n": int(take.size),
            "hi_mass_min": float(mass[take].min()),
            "hi_mass_median": float(np.median(mass[take])),
            "hi_strata": {f"match={int(m)},{'trained' if g else 'other'}": c
                          for (m, g), c in sorted(need.items())},
            "lo_n": int((lo & qmask).sum()),
        })

    left_hi = int(hi.sum())
    left_lo = int(lo.sum())
    print(f"selected: hi={left_hi} lo={left_lo}")
    for c in comp:
        print(" ", c)

    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(pool)
    out["mass_hi_760"] = hi
    out["mass_lo_760"] = lo
    out["mass_ps_probe"] = mass
    np.savez_compressed(OUT / "positions.npz", **out)

    config = {
        "arms": {
            "HI-RKL": {"model": "mass_hi_rkl", "flag": "mass_hi_760",
                       "loss": "rkl", "quadrant": "MIX"},
            "HI-FKL": {"model": "mass_hi_fkl", "flag": "mass_hi_760",
                       "loss": "fkl", "quadrant": "MIX"},
            "LO-RKL": {"model": "mass_lo_rkl", "flag": "mass_lo_760",
                       "loss": "rkl", "quadrant": "MIX"},
            "LO-FKL": {"model": "mass_lo_fkl", "flag": "mass_lo_760",
                       "loss": "fkl", "quadrant": "MIX"},
        }
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "selection_summary.json").write_text(json.dumps(
        {"seed": SEED, "per_quadrant": PER_QUAD, "lo_mass_floor": LO_MASS,
         "probe_coverage": int(ok.sum()), "hi_total": left_hi,
         "lo_total": left_lo, "composition": comp}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
