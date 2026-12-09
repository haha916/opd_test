#!/usr/bin/env python
"""Record zero-conflict positions and build the zero-conflict training set.

Background (2026-12-05/06): the full logit-conflict probe classifies each
design-caliber position (rkl1>0.2) by conflict mass = student prob on the
sign-reversed token set (top-64 combined force, gz_R*gz_F<0).
  zero-conflict = n_conflict == 0 (no sign-reversed token in top-64)

Task (tasks/zeroconf_20261206/):
  zeroconf_all  every probe-covered pool position with n_conflict == 0
  zeroconf_760  training set: per-(quadrant, top1match, trained) strata
                matched to mass_hi_760 counts, sampled from zeroconf_all
                excluding mass_hi_760 / mass_lo_760
  heavy_all     every probe-covered position with conflict_mass_ps > 0.5

Purpose of the follow-up 2-arm experiment (GPU): train RKL vs FKL on
zeroconf_760 and compare the direction pair against the heavy-position pair
(mass_hi: fkl-rkl = +0.81) and the near-zero pair (mass_lo, mass<0.01:
+0.30).  If the pair shrinks to ~0 on strict-zero positions, conflict
carries the RKL/FKL divergence; if it stays ~+0.30, the divergence is not
conflict-borne and the avoidance rule needs re-examination.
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
PROBE_SPECS = ["p2_hh_all", "p2_ll_all", "p0_lh", "p2_hl", "p1_hh"]  # first seen wins
MIXED = REPO / "tasks/sum_rkl_fkl_20261203/positions_mixed.npz"
FEAT = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"
MASS_TASK = REPO / "tasks/mass_select_20261205/positions.npz"
OUT = REPO / "tasks/zeroconf_20261206"
SEED = 20261206
HEAVY_T = 0.5


def main():
    with np.load(MIXED) as d:
        pool = {k: d[k].copy() for k in d.files}
    with np.load(FEAT) as d:
        feat = {k: d[k].copy() for k in d.files}
    with np.load(MASS_TASK) as d:
        mass_task = {k: d[k].copy() for k in d.files}
    assert np.array_equal(pool["traj"], feat["traj"]) and \
        np.array_equal(pool["pos"], feat["pos"])

    n = len(pool["traj"])
    idx_of = {(int(t), int(p)): i for i, (t, p) in
              enumerate(zip(pool["traj"], pool["pos"]))}
    rows_seen: dict = {}

    mass = np.full(n, np.nan)
    nconf = np.full(n, -1, dtype=int)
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
                    nconf[i] = int(r["n_conflict"])
    ok = ~np.isnan(mass)
    assert (nconf[ok] >= 0).all()
    print(f"probe coverage: {ok.sum()}/{n} pool positions "
          f"({100 * ok.mean():.1f}%)")

    zero = ok & (nconf == 0)
    heavy = ok & (mass > HEAVY_T)
    print(f"zero-conflict positions: {int(zero.sum())}  "
          f"heavy (mass>{HEAVY_T}): {int(heavy.sum())}")

    hs, ht, r1 = pool["hs"], pool["ht"], pool["rkl1"]
    match = feat["top1match_base"].astype(bool)
    trained = pool["mix_common_760"].astype(bool)
    floor = r1 > 0.2
    quads = {
        "HH": (hs > 1.0) & (ht > 1.0) & floor,
        "HL": (hs > 1.0) & (ht <= 1.0) & floor,
        "LH": (hs <= 1.0) & (ht > 1.0) & floor,
        "LL": (hs <= 1.0) & (ht <= 1.0) & floor,
    }
    hi = mass_task["mass_hi_760"].astype(bool)
    lo = mass_task["mass_lo_760"].astype(bool)

    rng = random.Random(SEED)
    zc = np.zeros(n, dtype=bool)
    comp = []
    for qname, qmask in quads.items():
        # target strata counts = mass_hi_760 composition in this quadrant
        hiq = hi & qmask
        need = defaultdict(int)
        for i in np.flatnonzero(hiq):
            need[(bool(match[i]), bool(trained[i]))] += 1
        got = {}
        for m in (True, False):
            for grp in (True, False):
                k = need[(m, grp)]
                if k == 0:
                    continue
                elig = np.flatnonzero(
                    qmask & zero & ~hi & ~lo &
                    (match == m) & (trained == grp))
                pick = rng.sample(list(elig), min(k, len(elig)))
                zc[pick] = True
                got[f"match={int(m)},{'trained' if grp else 'other'}"] = \
                    f"{len(pick)}/{k}"
        comp.append({"quadrant": qname, "target": int(hiq.sum()),
                     "got": int((zc & qmask).sum()),
                     "strata_fill": got,
                     "zero_in_quad": int((zero & qmask).sum())})

    print(f"selected zeroconf_760={int(zc.sum())}")
    for c in comp:
        print(" ", c)

    # how close was yesterday's mass_lo_760 to strict zero-conflict?
    lo_zero = int((lo & zero).sum())
    lo_small = int((lo & ok & (nconf > 0)).sum())
    print(f"mass_lo_760: strict zero {lo_zero}/760, "
          f"with tiny conflicts {lo_small}/760")

    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(pool)
    out["zeroconf_all"] = zero
    out["zeroconf_760"] = zc
    out["heavy_all"] = heavy
    out["mass_ps_probe"] = mass
    out["n_conflict_probe"] = nconf
    np.savez_compressed(OUT / "positions.npz", **out)

    config = {
        "arms": {
            "ZC-RKL": {"model": "zeroconf_rkl", "flag": "zeroconf_760",
                       "loss": "rkl", "quadrant": "MIX"},
            "ZC-FKL": {"model": "zeroconf_fkl", "flag": "zeroconf_760",
                       "loss": "fkl", "quadrant": "MIX"},
        }
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "selection_summary.json").write_text(json.dumps(
        {"seed": SEED, "zero_threshold": "n_conflict==0",
         "heavy_t": HEAVY_T, "probe_coverage": int(ok.sum()),
         "zeroconf_total": int(zero.sum()), "heavy_total": int(heavy.sum()),
         "zeroconf_760": int(zc.sum()), "composition": comp,
         "mass_lo_760_strict_zero": lo_zero,
         "mass_lo_760_tiny_conflict": lo_small}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
