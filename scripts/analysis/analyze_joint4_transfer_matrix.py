#!/usr/bin/env python
"""joint4 single-arm transfer matrix: source region x target region x channel.

Question (2026-12-04, conclusion addendum): training RKL or FKL on WHICH
source region produces the strongest RKL-type / FKL-type spillover onto the
other regions?  For every source arm (HH/HL/LH/LL x RKL/FKL) and every target
quadrant, report the same-channel effect (RKL arm -> dRKL; FKL arm -> dFKL)
and the cross-channel term, split by student-teacher top1 consistency.

All heldout / teacher positions are non-training positions, so the matrix is
a clean transfer readout (pool would include each arm's own 760 points and is
skipped here).

For each dataset and target quadrant, per (source, match) cell:
  n, mean base KL, mean dRKL / dFKL / dtotal of the source arm, contrib.

Example:
  python -I scripts/analysis/analyze_joint4_transfer_matrix.py \
    --eval-dir outputs/bal_joint4_20261129/eval \
    --pool-features outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz \
    --out-dir outputs/bal_joint4_20261129/transfer_matrix
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REGIONS = ["HH", "HL", "LH", "LL"]
SRC_ARMS = {r: (f"{r.lower()}_rkl", f"{r.lower()}_fkl") for r in REGIONS}


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def delta_values(d, arm, metric):
    if metric == "rkl":
        return d["rkl_base"].astype(np.float64) - d[f"rkl_{arm}"].astype(np.float64)
    if metric == "fkl":
        return d["fkl_base"].astype(np.float64) - d[f"fkl_{arm}"].astype(np.float64)
    if metric == "total":
        return (d["rkl_base"] - d[f"rkl_{arm}"] +
                d["fkl_base"] - d[f"fkl_{arm}"]).astype(np.float64)
    raise ValueError(metric)


def fmt(x, nd=4):
    return f"{x:+.{nd}f}"


def quad_masks(hs, ht, thresh=1.0):
    sh = hs > thresh
    th = ht > thresh
    return {"HH": sh & th, "HL": sh & ~th, "LH": ~sh & th, "LL": ~sh & ~th}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--pool-features", required=True,
                    help="only used to align pool; heldout/teacher carry features")
    ap.add_argument("--conf-thresh", type=float, default=0.5)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tau = args.conf_thresh

    pool_eval = load_npz(eval_dir / "pool_position_kl.npz")
    pool_feat = load_npz(args.pool_features)
    for k in ("traj", "pos"):
        if not np.array_equal(pool_eval[k], pool_feat[k]):
            raise SystemExit(f"pool eval/features misaligned on {k}")

    datasets = {
        "heldout": load_npz(eval_dir / "holdout_position_kl.npz"),
        "teacher": load_npz(eval_dir / "teacher_position_kl.npz"),
    }

    rows = []
    for ds_name, d in datasets.items():
        n_total = len(d["hs_base"])
        hs = d["hs_base"].astype(np.float64)
        ht = d["ht_base"].astype(np.float64)
        ps1 = d["ps1_base"].astype(np.float64)
        pt1 = d["pt1_base"].astype(np.float64)
        match = d["top1match_base"].astype(bool)
        both_conf = (ps1 >= tau) & (pt1 >= tau)
        quads = quad_masks(hs, ht)
        rkl_base = d["rkl_base"].astype(np.float64)
        fkl_base = d["fkl_base"].astype(np.float64)

        for tgt, tmask in quads.items():
            n_t = int(tmask.sum())
            for src, (arm_r, arm_f) in SRC_ARMS.items():
                deltas = {arm: {m: delta_values(d, arm, m)
                                for m in ("rkl", "fkl", "total")}
                          for arm in (arm_r, arm_f)}
                for mval in (True, False):
                    m = tmask & (match == mval)
                    n = int(m.sum())
                    if n == 0:
                        continue
                    bc = m & both_conf
                    row = {
                        "dataset": ds_name, "target": tgt, "source": src,
                        "top1match": mval, "n": n,
                        "base_rkl": float(rkl_base[m].mean()),
                        "base_fkl": float(fkl_base[m].mean()),
                    }
                    for arm, tag in ((arm_r, "rkl_arm"), (arm_f, "fkl_arm")):
                        for metric in ("rkl", "fkl", "total"):
                            row[f"{tag}_d{metric}"] = float(deltas[arm][metric][m].mean())
                    rows.append(row)
            log(f"{ds_name}/{tgt}: n={n_t}")

    fields = ["dataset", "target", "source", "top1match", "n",
              "base_rkl", "base_fkl",
              "rkl_arm_drkl", "rkl_arm_dfkl", "rkl_arm_dtotal",
              "fkl_arm_drkl", "fkl_arm_dfkl", "fkl_arm_dtotal"]
    with open(out / "transfer_matrix_cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    (out / "summary.json").write_text(json.dumps({"cells": rows}, indent=2))

    # ---- report ------------------------------------------------------------
    L = []
    A = L.append
    A("# joint4 单臂迁移矩阵：源区域 × 靶区域 × 通道（RKL/FKL）")
    A("")
    A("heldout / teacher 全部为非训练位置。Δ = KL(base) − KL(arm)，"
      "正值 = 更接近 teacher；同通道读数 = RKL 臂的 ΔRKL / FKL 臂的 ΔFKL；"
      "括号内为改善% = Δ/base（base > 0.05 才给）。")
    A("")

    for ds_name in datasets:
        A(f"## {ds_name}")
        A("")
        for channel, tag, metric in (("RKL 通道（RKL 臂的 ΔRKL）", "rkl_arm", "drkl"),
                                     ("FKL 通道（FKL 臂的 ΔFKL）", "fkl_arm", "dfkl")):
            A(f"### {channel}：源（行）× 靶（列），按 top1match")
            A("")
            A("| source | 靶 | match | n | base | mean Δ | 改善% |")
            A("|---|---|---|---:|---:|---:|---:|")
            base_key = "base_rkl" if metric == "drkl" else "base_fkl"
            for src in REGIONS:
                for tgt in REGIONS:
                    for mval in (True, False):
                        r = next((x for x in rows
                                  if x["dataset"] == ds_name and x["source"] == src
                                  and x["target"] == tgt and x["top1match"] == mval), None)
                        if r is None:
                            continue
                        delta = r[f"{tag}_{metric}"]
                        base = r[base_key]
                        pct = f"{100*delta/base:.1f}%" if base > 0.05 else "—"
                        A(f"| {src} | {tgt} | {mval} | {r['n']} | {base:.4f} "
                          f"| {fmt(delta)} | {pct} |")
            A("")
        # cross-channel damage: RKL arms' dFKL on mismatched cells
        A("### 交叉项：RKL 臂的 ΔFKL（不一致位置）")
        A("")
        A("| source | 靶 HH | 靶 HL | 靶 LH | 靶 LL |")
        A("|---|---:|---:|---:|---:|")
        for src in REGIONS:
            vals = []
            for tgt in REGIONS:
                r = next((x for x in rows if x["dataset"] == ds_name
                          and x["source"] == src and x["target"] == tgt
                          and x["top1match"] is False), None)
                vals.append(fmt(r["rkl_arm_dfkl"]) if r else "—")
            A(f"| {src} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")
        A("")

    A("## 判读")
    A("")
    A("- 同通道强度：哪个源区域训练 loss L，把别处的同种 KL 压得最多；")
    A("- 改善%消除了各靶区 base KL 量级差异（LL 的绝对 Δ 天然小）；")
    A("- 交叉项行检查 RKL 臂是否推高别处 FKL（hl_rkl 假设）。")
    (out / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
