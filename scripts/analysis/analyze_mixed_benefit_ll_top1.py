#!/usr/bin/env python
"""``benefit`` (HL->RKL + LH->FKL) on LL top1-inconsistent positions.

Follow-up to the joint4 LL top1-consistency strata: in the mixed 760-point
training, what does the ``benefit`` assignment do to the ~5% of LL positions
where student and teacher disagree on top-1?  Reference arms isolate the
changes:
  benefit - double_fkl : flips only HL (380 pts FKL->RKL)
  benefit - reverse    : flips all 760 (HL and LH swap losses)
  benefit - lh_rand_s* : HL flips to RKL, LH rule -> random half (3 seeds)

For pool / heldout / teacher:
  * per-arm cells on LL: top1match x both_confident, mean dRKL/dFKL/dtotal
    and contrib_total;
  * paired contrasts on LL, split by top1match, with dRKL/dFKL decomposition.

Example:
  python -I scripts/analysis/analyze_mixed_benefit_ll_top1.py \
    --eval-dir outputs/mixed_loss_3arm_20261202/eval \
    --pool-features outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz \
    --out-dir outputs/mixed_loss_3arm_20261202/ll_top1_benefit
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ["benefit", "double_fkl", "reverse", "half",
        "lh_rand_s1", "lh_rand_s2", "lh_rand_s3"]
PAIRS = [
    ("benefit", "double_fkl", "benefit − double_fkl（只翻 HL：FKL→RKL）"),
    ("benefit", "reverse", "benefit − reverse（HL、LH 同时翻转）"),
    ("benefit", "lh_rand_s1", "benefit − lh_rand_s1（HL 翻，LH 规则→随机）"),
    ("benefit", "lh_rand_s2", "benefit − lh_rand_s2"),
    ("benefit", "lh_rand_s3", "benefit − lh_rand_s3"),
]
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
    return {"HH": sh & th, "HL": sh & ~th, "LH": ~sh & th, "LL": ~sh & ~th}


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
    tau = args.conf_thresh
    tgt = args.target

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

    arm_rows = []
    pair_rows = []
    for ds_name, d in datasets.items():
        n_total = len(d["hs_base"])
        hs = d["hs_base"].astype(np.float64)
        ht = d["ht_base"].astype(np.float64)
        ps1 = d["ps1_base"].astype(np.float64)
        pt1 = d["pt1_base"].astype(np.float64)
        match = d["top1match_base"].astype(bool)
        both_conf = (ps1 >= tau) & (pt1 >= tau)
        quads = quad_masks(hs, ht)
        qmask = quads[tgt]
        n_q = int(qmask.sum())

        deltas = {a: {m: delta_values(d, a, m) for m in ("rkl", "fkl", "total")}
                  for a in ARMS}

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
                            "dataset": ds_name, "arm": arm, "metric": metric,
                            "top1match": mval, "both_confident": cval,
                            "n": n, "frac_target": n / n_q,
                            "mean_diff": mean,
                            "contrib_target": mean * n / n_q,
                            "contrib_total": mean * n / n_total,
                        })

        for a, b, label in PAIRS:
            for metric in ("rkl", "fkl", "total"):
                v = deltas[a][metric] - deltas[b][metric]
                for mval in (True, False):
                    m = qmask & (match == mval)
                    n = int(m.sum())
                    if n == 0:
                        continue
                    mean = float(v[m].mean())
                    pair_rows.append({
                        "dataset": ds_name, "contrast": f"{a} − {b}",
                        "label": label, "metric": metric,
                        "top1match": mval, "n": n,
                        "mean_diff": mean,
                        "contrib_target": mean * n / n_q,
                        "contrib_total": mean * n / n_total,
                    })

        log(f"{ds_name}: n={n_total} {tgt}={n_q} top1match=False n="
            f"{int((qmask & ~match).sum())}")

    def write(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

    write(out / "ll_arm_cells.csv", arm_rows,
          ["dataset", "arm", "metric", "top1match", "both_confident", "n",
           "frac_target", "mean_diff", "contrib_target", "contrib_total"])
    write(out / "ll_paired_contrasts.csv", pair_rows,
          ["dataset", "contrast", "label", "metric", "top1match", "n",
           "mean_diff", "contrib_target", "contrib_total"])
    (out / "summary.json").write_text(json.dumps(
        {"arms": ARMS, "pairs": [p[2] for p in PAIRS],
         "target": tgt, "conf_thresh": tau,
         "arm_cells": arm_rows, "paired": pair_rows}, indent=2))

    # ---- report ------------------------------------------------------------
    L = []
    A = L.append
    A(f"# 混合训练 `benefit`（HL→RKL + LH→FKL）对 {tgt} top1 不一致位置的影响")
    A("")
    A("数据：`outputs/mixed_loss_3arm_20261202/eval/`（共用 760 点的混合臂）。"
      "统一口径：**full-vocab 熵**，象限阈值 1.0；"
      f"`both_confident` = `ps1 ≥ {tau}` 且 `pt1 ≥ {tau}`。")
    A("")
    A("Δ = KL(base) − KL(arm)，正值 = 更接近 teacher；"
      "配对差 = Δ_a − Δ_b（正值 = a 在该格更好）。"
      "`contrib_total = mean × n / n_dataset`。")
    A("")

    for ds_name in datasets:
        d = datasets[ds_name]
        dmatch = d["top1match_base"].astype(bool)
        A(f"## {ds_name}")
        A("")
        # per-arm cells on the mismatch positions first (the question)
        A(f"### 各臂在 {tgt} top1 不一致位置的 ΔRKL / ΔFKL / Δtotal")
        A("")
        A("| arm | n | 占 " + tgt + " | mean ΔRKL | mean ΔFKL | mean Δtotal "
          "| contrib_total |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        agg = {}
        for r in arm_rows:
            if r["dataset"] != ds_name:
                continue
            key = (r["arm"], r["top1match"], r["metric"])
            e = agg.setdefault(key, {"n": 0, "sum": 0.0, "ct": 0.0})
            e["n"] += r["n"]
            e["sum"] += r["mean_diff"] * r["n"]
            e["ct"] += r["contrib_total"]
        n_tgt = int(quad_masks(d["hs_base"].astype(np.float64),
                               d["ht_base"].astype(np.float64))[tgt].sum())
        for arm in ARMS:
            n = agg.get((arm, False, "total"), {"n": 0})["n"]
            if n == 0:
                continue
            vals = {m: agg[(arm, False, m)]["sum"] / n for m in ("rkl", "fkl", "total")}
            ct = agg[(arm, False, "total")]["ct"]
            A(f"| {arm} | {n} | {100 * n / n_tgt:.1f}% "
              f"| {fmt(vals['rkl'])} | {fmt(vals['fkl'])} | {fmt(vals['total'])} "
              f"| {fmt(ct)} |")
        A("")
        # same for the matched mass, for contrast
        A(f"### 对照：各臂在 {tgt} top1 一致位置（合并 conf 格）")
        A("")
        A("| arm | n | mean ΔRKL | mean ΔFKL | mean Δtotal | contrib_total |")
        A("|---|---:|---:|---:|---:|---:|")
        for arm in ARMS:
            n = agg.get((arm, True, "total"), {"n": 0})["n"]
            if n == 0:
                continue
            vals = {m: agg[(arm, True, m)]["sum"] / n for m in ("rkl", "fkl", "total")}
            ct = agg[(arm, True, "total")]["ct"]
            A(f"| {arm} | {n} | {fmt(vals['rkl'])} | {fmt(vals['fkl'])} "
              f"| {fmt(vals['total'])} | {fmt(ct)} |")
        A("")
        # paired contrasts split by match
        A(f"### 配对参照（落在 {tgt} 上，按 top1match）")
        A("")
        A("| contrast | top1match | n | mean ΔRKL差 | mean ΔFKL差 | mean Δtotal差 "
          "| contrib_total |")
        A("|---|---|---:|---:|---:|---:|---:|")
        pagg = {}
        for r in pair_rows:
            if r["dataset"] != ds_name:
                continue
            key = (r["contrast"], r["top1match"], r["metric"])
            e = pagg.setdefault(key, {"n": 0, "sum": 0.0, "ct": 0.0})
            e["n"] += r["n"]
            e["sum"] += r["mean_diff"] * r["n"]
            e["ct"] += r["contrib_total"]
        for _, _, label in PAIRS:
            contrast = label.split("（")[0]
            for mval in (True, False):
                n = pagg.get((contrast, mval, "total"), {"n": 0})["n"]
                if n == 0:
                    continue
                vals = {m: pagg[(contrast, mval, m)]["sum"] / n
                        for m in ("rkl", "fkl", "total")}
                ct = pagg[(contrast, mval, "total")]["ct"]
                A(f"| {contrast} | {mval} | {n} | {fmt(vals['rkl'])} "
                  f"| {fmt(vals['fkl'])} | {fmt(vals['total'])} | {fmt(ct)} |")
            A("")
        A(f"（{tgt} top1match=False n={int((quad_masks(d['hs_base'].astype(np.float64), d['ht_base'].astype(np.float64))[tgt] & ~dmatch).sum())}；"
          f"match=True n={int((quad_masks(d['hs_base'].astype(np.float64), d['ht_base'].astype(np.float64))[tgt] & dmatch).sum())}）")
        A("")

    A("## 判读要点")
    A("")
    A("- `benefit` 含 380 个 HL-RKL 点：joint4 单臂里 `hl_rkl` 是唯一让 LL "
      "top1 不一致位置变差的臂（ΔFKL 显著为负）；`benefit` 同时含 380 个 "
      "LH-FKL 点，其迁移方向相反。两类迁移在不一致位置上如何合成是本表重点；")
    A("- `benefit − double_fkl` 只动 HL，是该现象的单变量读数；")
    A("- `benefit − reverse` 整体翻转，量级应介于两者之间。")
    (out / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
