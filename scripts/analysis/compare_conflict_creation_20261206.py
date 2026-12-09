#!/usr/bin/env python
"""Compare conflict creation: trained zeroconf finals vs the 12-05 base probe.

Question (user hypothesis, 2026-12-06): in dynamic training FKL turns
base-zero-conflict positions into sign-reversed ones while RKL does not.

For each flag region (zc760 / hi760 / lo760 / ll500) and each arm
(zeroconf_rkl / zeroconf_fkl, 600-step finals):
  - base==0 -> trained>0 : conflict creation rate (+ new-mass stats)
  - base>0            : mass change median, conflict-removal rate
Base = 12-05 full probe per-position CSVs (dedup first-seen over
p2_hh_all/p2_ll_all/p0_lh/p2_hl/p1_hh).  CPU-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BASE_ROOT = REPO / "outputs/logit_conflict_full_20261205"
PROBE_SPECS = ["p2_hh_all", "p2_ll_all", "p0_lh", "p2_hl", "p1_hh"]
ARMS = ("zeroconf_rkl", "zeroconf_fkl")
FLAGS = ("zc760", "hi760", "lo760", "ll500")
OUT = REPO / "outputs/conflict_creation_20261206"


def load_base():
    frames = []
    for s in PROBE_SPECS:
        f = BASE_ROOT / s / "positions.csv"
        if f.exists():
            df = pd.read_csv(f, usecols=["traj", "pos", "n_conflict",
                                         "conflict_mass_ps"])
            df["spec"] = s          # CSV 没有 spec 列，标注来源
            frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    allp["prio"] = allp["spec"].map({s: i for i, s in enumerate(PROBE_SPECS)})
    allp = (allp.sort_values("prio")
                .drop_duplicates(subset=["traj", "pos"], keep="first")
                .rename(columns={"n_conflict": "base_nconf",
                                 "conflict_mass_ps": "base_mass"}))
    return allp[["traj", "pos", "base_nconf", "base_mass"]]


def q(x, ps=(0.5, 0.9)):
    return {f"p{int(p * 100)}": float(pd.Series(x).quantile(p))
            for p in ps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base = load_base()
    print(f"base probe positions: {len(base)}")
    rows = []
    for arm in ARMS:
        f = out / arm / "positions.csv"
        if not f.exists():
            print(f"[warn] missing {f} (probe not run yet?)")
            continue
        z = pd.read_csv(f).rename(columns={
            "n_conflict": "arm_nconf", "conflict_mass_ps": "arm_mass",
            "region": "flag"})
        m = z.merge(base, on=["traj", "pos"], how="left")
        assert m["base_nconf"].notna().all(), "probe position outside base coverage"
        for flag in FLAGS:
            g = m[m.flag == flag]
            b0 = g[g.base_nconf == 0]
            bp = g[g.base_nconf > 0]
            new = b0[b0.arm_nconf > 0]
            nq = q(new.arm_mass) if len(new) else {"p50": None, "p90": None}
            rows.append({
                "arm": arm, "flag": flag, "n": len(g),
                "base_zero": len(b0), "base_pos": len(bp),
                # creation: base zero -> trained nonzero
                "create_rate": float((b0.arm_nconf > 0).mean()) if len(b0) else None,
                "create_n": int(len(new)),
                "new_mass_p50": nq["p50"], "new_mass_p90": nq["p90"],
                # deepening: base positive -> trained mass change
                "mass_change_median": (float((bp.arm_mass - bp.base_mass).median())
                                       if len(bp) else None),
                "remove_rate": float((bp.arm_nconf == 0).mean()) if len(bp) else None,
            })
    keys = sorted({k for r in rows for k in r})
    with open(out / "transitions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    L = ["# 冲突创生对比（训练后 vs base 探针）", "",
         "读数：create_rate = base 零冲突位在训练后出现反号 token 的比例；"
         "new_mass = 新冲突位的 mass 分位；mass_change_median = 原冲突位"
         "的 mass 变化；remove_rate = 原冲突变零冲突的比例。", ""]
    if rows:
        L.append("| arm | flag | n | base零/正 | create_rate | new_mass p50/p90 "
                 "| mass Δmedian | remove_rate |")
        L.append("|---|---|---|---|---|---|---|")
        for r in rows:
            L.append(
                f"| {r['arm']} | {r['flag']} | {r['n']} | "
                f"{r['base_zero']}/{r['base_pos']} | "
                f"{r['create_rate'] if r['create_rate'] is not None else '–'} | "
                f"{r.get('new_mass_p50') if r.get('new_mass_p50') is not None else '–'}/"
                f"{r.get('new_mass_p90') if r.get('new_mass_p90') is not None else '–'} | "
                f"{r['mass_change_median'] if r['mass_change_median'] is not None else '–'} | "
                f"{r['remove_rate'] if r['remove_rate'] is not None else '–'} |")
    else:
        L.append("（探针产物缺失，先跑 run_conflict_creation_probe）")
    (out / "REPORT_zh.md").write_text("\n".join(L))
    (out / "summary.json").write_text(
        json.dumps({"n_rows": len(rows)}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
