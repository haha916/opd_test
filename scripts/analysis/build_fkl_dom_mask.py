#!/usr/bin/env python
"""Build the FKL-dominant mask and its complement at the base student.

Definition (same as analyze_fkl_rkl_regions.py):
    FKL-dom = (FKL >= A) & (FKL > RATIO * RKL)
    RKL-dom = (RKL >= A) & (RKL > RATIO * FKL)

FKL and RKL are computed on the step-1 union (teacher top-60 + base student
top-60) with full-vocab-normalized probabilities.  The output positions.npz
has the canonical (traj, pos) layout expected by
train_fixed_pool_position_mask_loss.py.

Usage:
  python -I scripts/analysis/build_fkl_dom_mask.py \
    --out outputs/rkl_nonfkldom_20261125/positions.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
UNION = REPO / "outputs/long_run_20261112/rkl/step_0001.npz"
BASE = REPO / "outputs/repair_vs_ps_20261120/base_logp/checkpoint_logp.npz"
TEACHER = REPO / "outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"


def log(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", default=str(UNION))
    ap.add_argument("--base-logp", default=str(BASE))
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--a", type=float, default=0.1,
                    help="minimum FKL/RKL magnitude for dominance")
    ap.add_argument("--ratio", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    d = np.load(args.union)
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    tlens = np.zeros(64, dtype=int)
    tlens[tr] = lens
    coff = np.concatenate([[0], np.cumsum(tlens)])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(x) for x in lens])
    idx = coff[rt] + rp
    U = np.empty_like(d["u_ids"])
    TL = np.empty_like(d["u_t_logp"])
    U[idx] = d["u_ids"]
    TL[idx] = d["u_t_logp"]
    valid = U >= 0
    TL = np.where(valid, TL.astype(np.float32), -np.inf)
    lz = np.logaddexp.reduce(TL, axis=1)
    lpt = np.where(valid, TL - lz[:, None], -np.inf)
    pt = np.where(valid, np.exp(lpt), 0.0)

    z = np.load(args.base_logp)
    if not np.array_equal(z["u_ids"], U):
        raise SystemExit("base logp union does not match step_0001 union")
    lp = z["s_lp200"].astype(np.float32) - z["lz_full"][:, None]
    ps = np.where(valid, np.exp(np.where(valid, lp, -np.inf)), 0.0)
    lps = np.where(valid, lp, -np.inf)
    rkl = np.where(valid, ps * (lps - lpt), 0.0).sum(1)
    fkl = np.where(valid, pt * (lpt - lps), 0.0).sum(1)

    fdom = (fkl >= args.a) & (fkl > args.ratio * rkl)
    rdom = (rkl >= args.a) & (rkl > args.ratio * fkl)

    t = np.load(args.teacher)
    lengths = t["lengths"].astype(int)
    traj = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    pos = np.concatenate([np.arange(n, dtype=np.int32) for n in lengths])
    if len(traj) != len(fkl):
        raise SystemExit(f"layout mismatch: {len(traj)} vs {len(fkl)}")

    np.savez_compressed(
        out,
        traj=traj, pos=pos,
        fkl_dom=fdom, not_fkl_dom=~fdom,
        rkl_dom=rdom, not_rkl_dom=~rdom,
        fkl=fkl.astype(np.float32), rkl=rkl.astype(np.float32),
    )
    summary = {
        "definition": {"a": args.a, "ratio": args.ratio},
        "n_all": int(len(fkl)),
        "fkl_dom": {"n": int(fdom.sum()), "frac": float(fdom.mean()),
                    "fkl_share": float(fkl[fdom].sum() / fkl.sum()),
                    "rkl_share": float(rkl[fdom].sum() / rkl.sum())},
        "not_fkl_dom": {"n": int((~fdom).sum()),
                        "frac": float((~fdom).mean()),
                        "fkl_share": float(fkl[~fdom].sum() / fkl.sum()),
                        "rkl_share": float(rkl[~fdom].sum() / rkl.sum())},
        "rkl_dom": {"n": int(rdom.sum()), "frac": float(rdom.mean())},
        "out": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
