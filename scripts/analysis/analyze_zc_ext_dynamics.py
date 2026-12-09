#!/usr/bin/env python
"""Dynamics analysis for the zeroconf 200->600-step extension (2026-12-06).

Q1: does zeroconf-RKL FKL-harmlessness persist with more training?
    -> zc_rkl dFKL (HARM) by step {200,300,400,500,600} x quadrant x LL ht-bin.
Q2: where/when does zeroconf-FKL RKL-damage grow?
    -> zc_fkl dRKL (HARM), same grid; plus pool LL base-KL terciles.
Context: ZC direction pair (fkl-rkl on zeroconf_760, pool) by step;
own-channel deltas (OWN) as the "does it still learn" control.

Sources: merged 200-step evals (eval/{pool_position_kl,holdout_position_kl,
teacher_position_kl}.npz) + per-segment evals eval/ext/*_pos_{arm}_s{cum}.npz
(teacher/heldout) and eval/ext/pool_{arm}_s{cum}.npz (pool).
d = base - arm (positive = improvement).  CPU-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("zeroconf_rkl", "zeroconf_fkl")
STEPS = (200, 300, 400, 500, 600)
HT_BINS = [0.2, 0.5, 0.8, 1.0, 1.5, 3.0]
HT_LABELS = ["<0.2", "0.2-0.5", "0.5-0.8", "0.8-1(LL)", "1-1.5", "1.5-3", ">3"]


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def quadrant_of(hs, ht):
    return np.where(hs > 1, np.where(ht > 1, "HH", "HL"),
                    np.where(ht > 1, "LH", "LL"))


def ht_bin_of(ht):
    idx = np.digitize(ht, HT_BINS, right=True)
    return np.array([HT_LABELS[i] for i in idx])


def pool_index(P, traj, pos):
    key = {(int(t), int(p)): i for i, (t, p) in enumerate(zip(traj, pos))}
    return np.array([key[(int(t), int(p))]
                     for t, p in zip(P["traj"], P["pos"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/zeroconf_20261206")
    ap.add_argument("--positions",
                    default="tasks/zeroconf_20261206/positions.npz")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out_dir or root / "ext_dynamics")
    out.mkdir(parents=True, exist_ok=True)
    P = load_npz(args.positions)

    rows = []

    def emit(set_name, step, grid, d):
        if len(d) == 0:
            return
        rows.append({"set": set_name, "step": step, "grid": grid,
                     "mean": float(np.mean(d)), "median": float(np.median(d)),
                     "n": int(len(d)), "frac_improved": float((d > 0).mean())})

    def seg_path(kind, arm, step):
        if step == 200:
            return {"pool": root / "eval/pool_position_kl.npz",
                    "holdout": root / "eval/holdout_position_kl.npz",
                    "teacher": root / "eval/teacher_position_kl.npz"}[kind]
        if kind == "pool":
            return root / f"eval/ext/pool_{arm}_s{step}.npz"
        return root / f"eval/ext/{kind}_pos_{arm}_s{step}.npz"

    # ---------- teacher / heldout ----------
    for kind in ("teacher", "holdout"):
        set_name = "teacher" if kind == "teacher" else "heldout"
        for step in STEPS:
            files = {a: seg_path(kind, a, step) for a in ARMS}
            missing = [f for f in files.values() if not f.exists()]
            if missing:
                print(f"[warn] {set_name} step {step}: "
                      f"missing {[str(m) for m in missing]}")
                continue
            zs = {a: load_npz(files[a]) for a in ARMS}
            z0 = zs[ARMS[0]]
            hs = z0.get("hs_base")
            ht = z0.get("ht_base")
            q = quadrant_of(hs, ht) if hs is not None else None
            hb = ht_bin_of(ht) if ht is not None else None
            for arm in ARMS:
                z = zs[arm]
                pref = "fkl" if arm.endswith("fkl") else "rkl"
                other = "rkl" if pref == "fkl" else "fkl"
                d_own = z[f"{pref}_base"] - z[f"{pref}_{arm}"]
                d_harm = z[f"{other}_base"] - z[f"{other}_{arm}"]
                short = arm.split("_")[1]
                for tag, d in (("OWN", d_own), ("HARM", d_harm)):
                    emit(set_name, step, f"{tag}:{short}@ALL", d)
                    if q is not None:
                        for qq in ("HH", "HL", "LH", "LL"):
                            emit(set_name, step, f"{tag}:{short}@{qq}",
                                 d[q == qq])
                    if hb is not None:
                        for lab in HT_LABELS:
                            m = hb == lab
                            if m.sum():
                                emit(set_name, step,
                                     f"{tag}:{short}@ht{lab}", d[m])
            zf, zr = zs[ARMS[1]], zs[ARMS[0]]
            pair = ((zf["rkl_base"] - zf["rkl_zeroconf_fkl"]
                     + zf["fkl_base"] - zf["fkl_zeroconf_fkl"])
                    - (zr["rkl_base"] - zr["rkl_zeroconf_rkl"]
                       + zr["fkl_base"] - zr["fkl_zeroconf_rkl"]))
            emit(set_name, step, "PAIR:total", pair)

    # ---------- pool ----------
    base_pool = root / "eval/pool_position_kl.npz"
    if not base_pool.exists():
        print(f"[warn] missing {base_pool}")
        z0 = None
    if (base_pool.exists()):
        z0 = load_npz(base_pool)
        pidx = pool_index(P, z0["traj"], z0["pos"])
        hs = np.asarray(P["hs"])[pidx]
        ht = np.asarray(P["ht"])[pidx]
        q = quadrant_of(hs, ht)
        zc_pool = P["zeroconf_760"].astype(bool)[pidx]
        rb, fb = z0["rkl_base"], z0["fkl_base"]
        LL = q == "LL"
        ranks = np.empty(len(rb))
        ranks[LL] = ((rb[LL] + fb[LL]).argsort().argsort()
                     / max(1, LL.sum()))
        qbin = np.full(len(rb), "", dtype=object)
        qbin[LL] = np.array(["lo", "mid", "hi"])[
            np.minimum((ranks[LL] * 3).astype(int), 2)]

        for step in STEPS:
            zs = {}
            for arm in ARMS:
                f = seg_path("pool", arm, step)
                if not f.exists():
                    zs = None
                    break
                zs[arm] = load_npz(f)
            if zs is None:
                print(f"[warn] pool step {step}: missing segment files")
                continue
            for arm in ARMS:
                z = zs[arm]
                d = {m: z[f"{m}_base"] - z[f"{m}_{arm}"]
                     for m in ("rkl", "fkl")}
                short = arm.split("_")[1]
                for qq in ("HH", "HL", "LH", "LL"):
                    emit("pool", step, f"TOTAL:{short}@{qq}",
                         (d["rkl"] + d["fkl"])[q == qq])
                for lab in ("lo", "mid", "hi"):
                    m = qbin == lab
                    emit("pool", step, f"HARM:{short}:rkl@LLbase{lab}",
                         d["rkl"][m])
                    emit("pool", step, f"OWN:{short}:fkl@LLbase{lab}",
                         d["fkl"][m])
                emit("pool", step, f"TOTAL:{short}@ALL", d["rkl"] + d["fkl"])
            zf, zr = zs[ARMS[1]], zs[ARMS[0]]
            pair = ((rb - z0["rkl_zeroconf_fkl"]
                     + fb - z0["fkl_zeroconf_fkl"])
                    - (rb - z0["rkl_zeroconf_rkl"]
                       + fb - z0["fkl_zeroconf_rkl"]))
            emit("pool", step, "PAIR:total@zc760", pair[zc_pool])

    # ---------- outputs ----------
    keys = sorted({k for r in rows for k in r})
    with open(out / "dynamics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def table(set_name, prefix):
        sel = [r for r in rows if r["set"] == set_name
               and r["grid"].startswith(prefix)]
        grids = sorted({r["grid"] for r in sel})
        L = ["| grid | " + " | ".join(f"step{s}" for s in STEPS) + " |",
             "|---|" + "---|" * len(STEPS)]
        for g in grids:
            cells = []
            for s in STEPS:
                v = [r for r in sel if r["grid"] == g and r["step"] == s]
                cells.append(f"{v[0]['mean']:+.4f}" if v else "–")
            L.append(f"| {g} | " + " | ".join(cells) + " |")
        return "\n".join(L)

    L = ["# zeroconf 200→600 步动力学", "",
         "Δ = base − arm（正 = 改善）。HARM = 伤害通道（fkl 臂看 Δrkl、"
         "rkl 臂看 Δfkl）；OWN = 自己通道；PAIR = ZC 同位配对（fkl−rkl）。",
         "分段续训：每段 100 步、从上一段 checkpoint 重新初始化 Adam。", ""]
    for set_name in ("teacher", "heldout", "pool"):
        if any(r["set"] == set_name for r in rows):
            for prefix in ("HARM:", "OWN:", "TOTAL:", "PAIR:"):
                L.append(f"## {set_name} · {prefix.rstrip(':')}")
                L.append("")
                L.append(table(set_name, prefix))
                L.append("")
    (out / "REPORT_zh.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(
        {"n_rows": len(rows),
         "steps_present": sorted({r["step"] for r in rows})}, indent=2))
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
