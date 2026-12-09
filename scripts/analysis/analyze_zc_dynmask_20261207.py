#!/usr/bin/env python
"""Analyzer for the dynamic zero-conflict mask experiment (2026-12-07).

Reads outputs/zc_dynmask_20261207/eval/per_arm/*.{npz,json} plus each arm's
train/mask_history/refresh_log.jsonl, and writes REPORT_zh.md + summary.json:

1. per-arm mean delta vs base per eval set (pool / holdout_pos / teacher_pos,
   metrics rkl+fkl);
2. paired dynamic-vs-static contrasts within each loss (per-position delta
   deltas on the shared eval positions);
3. mask-membership curve per dynamic arm (active count per refresh step).

CPU-only.  Smoke against the 12-06 zeroconf arms (same schema, no dyn arms,
no mask history) via:
  python -I scripts/analysis/analyze_zc_dynmask_20261207.py \
    --root outputs/zeroconf_20261206 --arms zcst_rkl=zeroconf_rkl \
    zcst_fkl=zeroconf_fkl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SETS = ("pool", "holdout_pos", "teacher_pos")


def load_positions(per: Path, prefix: str, arm: str):
    f = per / f"{prefix}_{arm}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    tkey = "traj" if "traj" in d.files else ("row" if "row" in d.files else None)
    if tkey is None:
        return None
    n = len(d["pos"])
    cols = [c for c in d.files if c not in (tkey, "pos")
            and getattr(d[c], "shape", (0,))[0] == n]
    df = pd.DataFrame({"traj": d[tkey], "pos": d["pos"]})
    for c in cols:
        df[c] = d[c]
    return df


def arm_deltas(df: pd.DataFrame, arm: str, metric: str):
    b = df[f"{metric}_base"].to_numpy(float)
    a = df[f"{metric}_{arm}"].to_numpy(float)
    return b - a            # positive = arm closer to teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "outputs/zc_dynmask_20261207"))
    ap.add_argument("--arms", nargs="*", default=[
        "zcst_rkl", "zcst_fkl", "zcdyn_rkl", "zcdyn_fkl"],
        help="arm names; 'alias=realname' maps logical to on-disk name")
    ap.add_argument("--pairs", nargs="*", default=[
        "rkl:zcdyn_rkl-zcst_rkl", "fkl:zcdyn_fkl-zcst_fkl"],
        help="paired contrasts 'metric:armA-armB' (delta A minus delta B)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    per = root / "eval" / "per_arm"
    out = Path(args.out_dir) if args.out_dir else root / "dyn_analysis"
    out.mkdir(parents=True, exist_ok=True)

    mapping = {}
    arms = []
    for a in args.arms:
        logical, _, real = a.partition("=")
        real = real or logical
        mapping[logical] = real
        arms.append(logical)

    data = {}   # set -> {arm: df}
    for st in SETS:
        data[st] = {}
        for a in arms:
            df = load_positions(per, st, mapping[a])
            if df is None:
                continue
            # on-disk metric columns are keyed by the real arm name; rename
            # to the logical name so arm_deltas(df, a, ...) works uniformly
            real = mapping[a]
            ren = {f"{m}_{real}": f"{m}_{a}"
                   for m in ("rkl", "fkl") if f"{m}_{real}" in df.columns}
            data[st][a] = df.rename(columns=ren)

    rows, pair_rows = [], []
    for st in SETS:
        for a in arms:
            df = data[st].get(a)
            if df is None:
                continue
            rec = {"set": st, "arm": a, "n": len(df)}
            for m in ("rkl", "fkl", "total"):
                if m == "total":
                    d = (arm_deltas(df, a, "rkl") + arm_deltas(df, a, "fkl"))
                else:
                    d = arm_deltas(df, a, m)
                rec[f"d_{m}"] = float(np.mean(d))
            rows.append(rec)

    for spec in args.pairs:
        m, _, names = spec.partition(":")
        a, b = names.split("-", 1)
        for st in SETS:
            da, db = data[st].get(a), data[st].get(b)
            if da is None or db is None:
                continue
            j = da[["traj", "pos"]].merge(
                db[["traj", "pos"]], on=["traj", "pos"])
            if len(j) != len(da):
                j = da.merge(db, on=["traj", "pos"], suffixes=("_a", "_b"))
            for metric in ("rkl", "fkl", "total"):
                if metric == "total":
                    da_v = arm_deltas(da, a, "rkl") + arm_deltas(da, a, "fkl")
                    db_v = arm_deltas(db, b, "rkl") + arm_deltas(db, b, "fkl")
                else:
                    da_v = arm_deltas(da, a, metric)
                    db_v = arm_deltas(db, b, metric)
                diff = da_v - db_v          # positive = dynamic better
                n = len(diff)
                mean = float(np.mean(diff))
                if n > 200_000:
                    # analytic normal approx (bootstrap too slow at 2M rows)
                    se = float(np.std(diff) / np.sqrt(n))
                    lo, hi = mean - 1.96 * se, mean + 1.96 * se
                    method = "normal"
                else:
                    rng = np.random.default_rng(0)
                    boots = np.array([
                        float(np.mean(diff[rng.integers(0, n, n)]))
                        for _ in range(1000)])
                    lo = float(np.percentile(boots, 2.5))
                    hi = float(np.percentile(boots, 97.5))
                    method = "boot"
                pair_rows.append({
                    "set": st, "metric": metric, "pair": f"{a}-{b}",
                    "mean": mean, "ci_lo": lo, "ci_hi": hi,
                    "ci_method": method, "n": int(n),
                })

    # mask membership curve
    mask_rows = []
    for a in arms:
        hist = root / mapping[a] / "train" / "mask_history" / "refresh_log.jsonl"
        if not hist.exists():
            continue
        for line in hist.read_text().splitlines():
            r = json.loads(line)
            mask_rows.append({"arm": a, **r})

    L = ["# 动态零冲突 mask 实验(100 步,静态 vs 动态)", "",
         "Δ = base − arm(正 = 更接近老师)。", ""]
    if rows:
        L += ["## 各臂 Δ(base 对照)", "",
              "| set | arm | n | Δrkl | Δfkl | Δtotal |", "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['set']} | {r['arm']} | {r['n']} | "
                     f"{r['d_rkl']:.4f} | {r['d_fkl']:.4f} | {r['d_total']:.4f} |")
        L.append("")
    if pair_rows:
        L += ["## 配对差(动态 − 静态,正 = 动态更优)", "",
              "| set | metric | pair | mean | 95% CI | n |",
              "|---|---|---|---|---|---|"]
        for r in pair_rows:
            L.append(f"| {r['set']} | {r['metric']} | {r['pair']} | "
                     f"{r['mean']:+.4f} | [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                     f"| {r['n']} |")
        L.append("")
    if mask_rows:
        L += ["## mask 收缩轨迹(动态臂)", "", "| arm | step | event | conflict | dropped | active_after |",
              "|---|---|---|---|---|---|"]
        for r in mask_rows:
            L.append(f"| {r['arm']} | {r['step']} | {r['event']} | "
                     f"{r.get('n_conflict', '–')} | {r.get('n_dropped', '–')} | "
                     f"{r.get(r.get('event') == 'refresh' and 'n_active_after' or 'n_active', '–')} |")
        L.append("")
    if not rows:
        L.append("(eval 产物缺失:先跑 tasks/zc_dynmask_20261207/run_train_eval.sh)")

    (out / "REPORT_zh.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(
        {"arms": rows, "pairs": pair_rows, "mask": mask_rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
