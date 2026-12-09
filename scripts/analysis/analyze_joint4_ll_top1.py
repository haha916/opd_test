#!/usr/bin/env python
"""Top1-consistency stratified effects on the LL region, joint4 single arms.

Context: the mixed-loss LL strata analysis (``analyze_ll_strata.py``) found the
``double_fkl - reverse`` difference inside LL splits into two sub-populations
with opposite signs: ~94% top1-matching positions move a little each (sign
tracks RKL), while the ~5% top1-mismatching positions move ~10x more in the
opposite direction.  This script asks the joint4 single-arm version of the
follow-up question: **on LL positions, do the single-quadrant training arms
(HH/HL/LH/LL x RKL/FKL) act the same way once you split by top1 consistency?**
i.e. is the LL response to training another region (HH/HL/LH) the same as the
LL region's own arm, cell by cell?

For each dataset (pool / heldout / teacher):
  * every quadrant Q in {HH, HL, LH, LL} (full-vocab entropies, threshold 1.0);
  * every arm a in the 8 single arms: Delta = KL(base) - KL(a);
  * cells top1match x both_confident (ps1 >= tau and pt1 >= tau):
    n, mean dRKL/dFKL/dtotal, contrib_Q = mean * n / n_Q,
    contrib_total = mean * n / n_dataset;
  * paired source-region contrasts on the target quadrant: for each training
    region R, diff = Delta(R-RKL) - Delta(R-FKL) (positive = RKL arm better),
    again split by top1match x both_confident.

The pool base features (full-vocab hs/ht/ps1/pt1/top1match) are not stored in
``pool_position_kl.npz``; pass the shared ``pool_base_features.npz`` (same
selected_64 positions, aligned on (traj, pos)).

Example:
  python -I scripts/analysis/analyze_joint4_ll_top1.py \
    --eval-dir outputs/bal_joint4_20261129/eval \
    --pool-features outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz \
    --out-dir outputs/bal_joint4_20261129/ll_top1_strata
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ["hh_rkl", "hh_fkl", "hl_rkl", "hl_fkl",
        "lh_rkl", "lh_fkl", "ll_rkl", "ll_fkl"]
REGIONS = ["HH", "HL", "LH", "LL"]


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def metric_values(d, arm, metric):
    if metric == "rkl":
        return d[f"rkl_{arm}"].astype(np.float64)
    if metric == "fkl":
        return d[f"fkl_{arm}"].astype(np.float64)
    if metric == "total":
        return (d[f"rkl_{arm}"] + d[f"fkl_{arm}"]).astype(np.float64)
    raise ValueError(metric)


def delta_values(d, arm, metric):
    """Delta = KL(base) - KL(arm); positive = closer to the teacher."""
    return metric_values(d, "base", metric) - metric_values(d, arm, metric)


def fmt(x, nd=5):
    return f"{x:+.{nd}f}"


def quad_masks(hs, ht, thresh=1.0):
    sh = hs > thresh
    th = ht > thresh
    return {
        "HH": sh & th,
        "HL": sh & ~th,
        "LH": ~sh & th,
        "LL": ~sh & ~th,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--pool-features", required=True)
    ap.add_argument("--conf-thresh", type=float, default=0.5)
    ap.add_argument("--target", default="LL", choices=REGIONS)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool_eval = load_npz(eval_dir / "pool_position_kl.npz")
    pool_feat = load_npz(args.pool_features)
    for k in ("traj", "pos"):
        if not np.array_equal(pool_eval[k], pool_feat[k]):
            raise SystemExit(f"pool eval/features misaligned on {k}")
    pool = dict(pool_eval)
    for k in ("hs_base", "ht_base", "ps1_base", "pt1_base", "top1match_base"):
        pool[k] = pool_feat[k]

    datasets = {
        "pool": pool,
        "heldout": load_npz(eval_dir / "holdout_position_kl.npz"),
        "teacher": load_npz(eval_dir / "teacher_position_kl.npz"),
    }

    tau = args.conf_thresh
    arm_rows = []   # dataset x quadrant x arm x cell
    pair_rows = []  # dataset x target quadrant x source region x cell

    for ds_name, d in datasets.items():
        n_total = len(d["hs_base"])
        hs = d["hs_base"].astype(np.float64)
        ht = d["ht_base"].astype(np.float64)
        ps1 = d["ps1_base"].astype(np.float64)
        pt1 = d["pt1_base"].astype(np.float64)
        match = d["top1match_base"].astype(bool)
        both_conf = (ps1 >= tau) & (pt1 >= tau)

        quads = quad_masks(hs, ht)

        deltas = {a: {m: delta_values(d, a, m) for m in ("rkl", "fkl", "total")}
                  for a in ARMS}

        # ---- per-arm cells inside every quadrant ---------------------------
        for qname, qmask in quads.items():
            n_q = int(qmask.sum())
            for arm in ARMS:
                for metric in ("rkl", "fkl", "total"):
                    v = deltas[arm][metric]
                    for mval in (True, False):
                        for cval in (True, False):
                            m = qmask & (match == mval) & (both_conf == cval)
                            n = int(m.sum())
                            if n == 0:
                                continue
                            mean = float(v[m].mean())
                            arm_rows.append({
                                "dataset": ds_name, "quadrant": qname,
                                "arm": arm, "metric": metric,
                                "top1match": mval, "both_confident": cval,
                                "n": n, "frac_quad": n / n_q,
                                "mean_diff": mean,
                                "contrib_quad": mean * n / n_q,
                                "contrib_total": mean * n / n_total,
                            })

        # ---- paired source-region contrasts inside the target quadrant -----
        tgt = quads[args.target]
        n_tgt = int(tgt.sum())
        for region in REGIONS:
            da = {m: deltas[f"{region.lower()}_rkl"][m] for m in ("rkl", "fkl", "total")}
            db = {m: deltas[f"{region.lower()}_fkl"][m] for m in ("rkl", "fkl", "total")}
            for metric in ("rkl", "fkl", "total"):
                v = da[metric] - db[metric]
                for mval in (True, False):
                    for cval in (True, False):
                        m = tgt & (match == mval) & (both_conf == cval)
                        n = int(m.sum())
                        if n == 0:
                            continue
                        mean = float(v[m].mean())
                        pair_rows.append({
                            "dataset": ds_name, "target": args.target,
                            "source": region, "metric": metric,
                            "top1match": mval, "both_confident": cval,
                            "n": n, "frac_target": n / n_tgt,
                            "mean_diff": mean,
                            "contrib_target": mean * n / n_tgt,
                            "contrib_total": mean * n / n_total,
                        })

        tgt_match_frac = 100 * match[tgt].mean()
        tgt_conf_frac = 100 * both_conf[tgt].mean()
        log(f"{ds_name}: n={n_total} {args.target}={n_tgt} "
            f"({100*n_tgt/n_total:.1f}%) top1match={tgt_match_frac:.1f}% "
            f"both_conf={tgt_conf_frac:.1f}%")

    # ---- write CSVs --------------------------------------------------------
    def write(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

    write(out / "quad_arm_top1_cells.csv", arm_rows,
          ["dataset", "quadrant", "arm", "metric", "top1match",
           "both_confident", "n", "frac_quad", "mean_diff",
           "contrib_quad", "contrib_total"])
    write(out / "paired_source_on_target.csv", pair_rows,
          ["dataset", "target", "source", "metric", "top1match",
           "both_confident", "n", "frac_target", "mean_diff",
           "contrib_target", "contrib_total"])

    summary = {"arms": ARMS, "target": args.target,
               "conf_thresh": tau, "arm_cells": arm_rows,
               "paired": pair_rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- report ------------------------------------------------------------
    L = []
    A = L.append
    A(f"# joint4 单臂 × top1 一致性：{args.target} 区域的响应")
    A("")
    A("数据：`outputs/bal_joint4_20261129/eval/`（8 个单臂，一臂一个象限 × 一个 loss）。"
      "统一口径：**full-vocab 熵**，象限阈值 1.0；"
      f"`both_confident` = `ps1 ≥ {tau}` 且 `pt1 ≥ {tau}`。")
    A("")
    A("Δ = KL(base) − KL(arm)，正值 = 该臂比 base 更接近 teacher；"
      "配对差 = Δ(RKL臂) − Δ(FKL臂)，正值 = 该源区域的 RKL 臂更好。"
      "`contrib_total = mean × n / n_dataset`。")
    A("")

    tgt = args.target
    for ds_name in datasets:
        A(f"## {ds_name}")
        A("")
        # total-only per-arm table on the target quadrant
        A(f"### 各臂在 {tgt} 的 top1match × both_confident（total）")
        A("")
        A("| arm | top1match | both_conf | n | 占 " + tgt +
          " | mean Δtotal | contrib_total |")
        A("|---|---|---|---:|---:|---:|---:|")
        for arm in ARMS:
            for r in arm_rows:
                if (r["dataset"] == ds_name and r["quadrant"] == tgt
                        and r["arm"] == arm and r["metric"] == "total"):
                    A(f"| {arm} | {r['top1match']} | {r['both_confident']} "
                      f"| {r['n']} | {100*r['frac_quad']:.1f}% "
                      f"| {fmt(r['mean_diff'])} | {fmt(r['contrib_total'])} |")
            A("")
        # dRKL / dFKL by match, aggregated over conf cells (per arm).
        # Conf-cell counts are metric-independent, so take n from the total
        # rows and weight each metric's cell means by the same counts.
        A(f"### 各臂在 {tgt}：ΔRKL / ΔFKL 按 top1match（合并 conf 格）")
        A("")
        A("| arm | top1match | n | mean ΔRKL | mean ΔFKL | mean Δtotal |")
        A("|---|---|---:|---:|---:|---:|")
        agg = {}
        for r in arm_rows:
            if r["dataset"] != ds_name or r["quadrant"] != tgt:
                continue
            key = (r["arm"], r["top1match"], r["metric"])
            e = agg.setdefault(key, {"n": 0, "sum": 0.0})
            e["n"] += r["n"]
            e["sum"] += r["mean_diff"] * r["n"]
        for arm in ARMS:
            for mval in (True, False):
                n = agg.get((arm, mval, "total"), {"n": 0})["n"]
                if n == 0:
                    continue
                vals = {m: agg[(arm, mval, m)]["sum"] / n
                        for m in ("rkl", "fkl", "total")}
                A(f"| {arm} | {mval} | {n} | {fmt(vals['rkl'])} "
                  f"| {fmt(vals['fkl'])} | {fmt(vals['total'])} |")
        A("")
        # paired source contrasts on the target quadrant
        A(f"### 源区域配对差（RKL臂 − FKL臂）落在 {tgt} 上，按 top1match")
        A("")
        A("| source | top1match | n | mean ΔRKL差 | mean ΔFKL差 | mean Δtotal差 "
          "| contrib_total |")
        A("|---|---|---:|---:|---:|---:|---:|")
        pagg = {}
        for r in pair_rows:
            if r["dataset"] != ds_name:
                continue
            key = (r["source"], r["top1match"], r["metric"])
            e = pagg.setdefault(key, {"n": 0, "sum": 0.0, "ct": 0.0})
            e["n"] += r["n"]
            e["sum"] += r["mean_diff"] * r["n"]
            e["ct"] += r["contrib_total"]
        for region in REGIONS:
            for mval in (True, False):
                n = pagg.get((region, mval, "total"), {"n": 0})["n"]
                if n == 0:
                    continue
                vals = {m: pagg[(region, mval, m)]["sum"] / n
                        for m in ("rkl", "fkl", "total")}
                ct = pagg[(region, mval, "total")]["ct"]
                A(f"| {region} | {mval} | {n} | {fmt(vals['rkl'])} "
                  f"| {fmt(vals['fkl'])} | {fmt(vals['total'])} | {fmt(ct)} |")
            A("")
        # other quadrants, quick cross-region view (all arms averaged)
        A("### 对照：各象限内部 8 臂平均 Δtotal（按 top1match）")
        A("")
        A("| quadrant | top1match | n（位置数） | mean Δtotal |")
        A("|---|---|---:|---:|")
        d = datasets[ds_name]
        dhs = d["hs_base"].astype(np.float64)
        dht = d["ht_base"].astype(np.float64)
        dmatch = d["top1match_base"].astype(bool)
        dq = quad_masks(dhs, dht)
        qagg = {}
        for r in arm_rows:
            if r["dataset"] != ds_name or r["metric"] != "total":
                continue
            key = (r["quadrant"], r["top1match"])
            e = qagg.setdefault(key, {"n": 0, "sum": 0.0})
            e["n"] += r["n"]
            e["sum"] += r["mean_diff"] * r["n"]
        for qname in REGIONS:
            for mval in (True, False):
                e = qagg.get((qname, mval))
                if not e or e["n"] == 0:
                    continue
                n_pos = int((dq[qname] & (dmatch == mval)).sum())
                A(f"| {qname} | {mval} | {n_pos} "
                  f"| {fmt(e['sum'] / e['n'])} |")
        A("")

    A("## 判读")
    A("")
    A(f"- 主问题：在 {tgt} 位置上，训练其他区域（HH/HL/LH）的臂与 {tgt} 自己的臂，"
      "在 top1 一致 / 不一致两类位置上的作用方向和幅度是否相同；")
    A("- 源区域配对差表里，若各 source 的 RKL−FKL 差在 top1match=True/False 两类"
      "位置上方向一致、幅度同量级，则“源区域不影响 top1 一致性分层下的响应结构”；"
      "若方向或幅度明显不同，则训练区域的身份会改变它在 "
      f"{tgt} 上的作用方式。")
    (out / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
