#!/usr/bin/env python
"""Build the positions npz for the conflict-creation probe (2026-12-06).

Flags (over the standard 86,803-row pool, same traj/pos as positions_mixed):
  zc760  zeroconf_760  (strict zero-conflict training set, 520)
  hi760  mass_hi_760   (heavy-conflict set, from mass_select task)
  lo760  mass_lo_760   (near-zero-mass set)
  ll500  random 500 from probe-covered LL (seed 20261206) -- generic LL view

All four sets are inside the 12-05 full-probe coverage, so base conflict
values exist for every probed position.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MIXED = REPO / "tasks/sum_rkl_fkl_20261203/positions_mixed.npz"
ZC = REPO / "tasks/zeroconf_20261206/positions.npz"
MASS = REPO / "tasks/mass_select_20261205/positions.npz"
OUT = REPO / "tasks/zeroconf_20261206/probe_positions.npz"
SEED = 20261206


def main():
    with np.load(MIXED) as d:
        out = {k: d[k].copy() for k in
               ("traj", "pos", "hs", "ht", "rkl1", "mix_common_760")}
    with np.load(ZC) as d:
        out["zc760"] = d["zeroconf_760"].copy()
        covered = d["n_conflict_probe"] >= 0
        LL = d["orig_LL"].astype(bool)
    with np.load(MASS) as d:
        out["hi760"] = d["mass_hi_760"].copy()
        out["lo760"] = d["mass_lo_760"].copy()

    rng = random.Random(SEED)
    idx = np.flatnonzero(LL & covered)
    pick = rng.sample(list(idx), 500)
    ll = np.zeros(len(out["traj"]), dtype=bool)
    ll[pick] = True
    out["ll500"] = ll

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT}: "
          + ", ".join(f"{k}={int(np.asarray(v).sum())}"
                      for k, v in out.items() if k.startswith(("zc", "hi", "lo", "ll"))))


if __name__ == "__main__":
    main()
