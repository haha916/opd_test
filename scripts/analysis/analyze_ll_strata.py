#!/usr/bin/env python
"""Stratify the LL region for the double_fkl - reverse contrast.

Question: on teacher (and heldout / pool) LL positions
(``H_S <= 1 and H_T <= 1`` under a unified full-vocab definition), is the
double_fkl - reverse difference diffuse across many top-1-agreeing positions,
or concentrated in a few positions where both the student and the teacher are
confident but pick different top-1 tokens?

For each dataset the script reports, within LL:
  * base-KL quintile x top1match cells: n, mean dRKL/dFKL/total,
    contribution to the dataset-wide mean (mean * n / n_total);
  * a confidence table: top1match x both_confident
    (ps1 >= tau and pt1 >= tau), with the same metrics;
  * a sensitivity with the full-vocab RKL > 0.2 filter.

All features are full-vocab: hs/ht/ps1/pt1/top1match.  The pool base features
come from ``eval_holdout_position_kl.py`` on selected_64 (same 86,803 rows).

Example:
  python -I scripts/analysis/analyze_ll_strata.py \
    --pool-eval outputs/mixed_loss_3arm_20261202/eval/pool_position_kl.npz \
    --pool-features outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz \
    --heldout-eval outputs/mixed_loss_3arm_20261202/eval/holdout_position_kl.npz \
    --teacher-eval outputs/mixed_loss_3arm_20261202/eval/teacher_position_kl.npz \
    --arm-a double_fkl --arm-b reverse \
    --out-dir outputs/mixed_loss_3arm_20261202/ll_strata
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BIN_NAMES = ["Q1", "Q2", "Q3", "Q4", "Q5"]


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


def cell_stats(v, mask, n_total, n_ll):
    n = int(mask.sum())
    if n == 0:
        return None
    mean = float(v[mask].mean())
    return {
        "n": n,
        "frac_ll": n / n_ll,
        "mean_diff": mean,
        "contrib_ll": mean * n / n_ll,
        "contrib_total": mean * n / n_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-eval", required=True)
    ap.add_argument("--pool-features", required=True)
    ap.add_argument("--heldout-eval", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--arm-a", default="double_fkl")
    ap.add_argument("--arm-b", default="reverse")
    ap.add_argument("--conf-thresh", type=float, default=0.5)
    ap.add_argument("--rkl-filter", type=float, default=0.2)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- load datasets -----------------------------------------------------
    pool_eval = load_npz(args.pool_eval)
    pool_feat = load_npz(args.pool_features)
    for k in ("traj", "pos"):
        if not np.array_equal(pool_eval[k], pool_feat[k]):
            raise SystemExit(f"pool eval/features misaligned on {k}")
    pool = dict(pool_eval)
    for k in ("hs_base", "ht_base", "ps1_base", "pt1_base",
              "pt_at_s1_base", "top1match_base"):
        pool[k] = pool_feat[k]

    datasets = {
        "pool": pool,
        "heldout": load_npz(args.heldout_eval),
        "teacher": load_npz(args.teacher_eval),
    }

    all_rows = []
    conf_rows = []
    filt_rows = []

    for ds_name, d in datasets.items():
        n_total = len(d["hs_base"])
        hs = d["hs_base"].astype(np.float64)
        ht = d["ht_base"].astype(np.float64)
        ps1 = d["ps1_base"].astype(np.float64)
        pt1 = d["pt1_base"].astype(np.float64)
        match = d["top1match_base"].astype(bool)
        rkl_base = d["rkl_base"].astype(np.float64)
        fkl_base = d["fkl_base"].astype(np.float64)
        kl = rkl_base + fkl_base

        ll = (hs <= 1.0) & (ht <= 1.0)
        n_ll = int(ll.sum())

        da = {m: delta_values(d, args.arm_a, m) for m in ("rkl", "fkl", "total")}
        db = {m: delta_values(d, args.arm_b, m) for m in ("rkl", "fkl", "total")}
        diff = {m: da[m] - db[m] for m in da}

        # KL quintiles within LL
        qs = np.quantile(kl[ll], np.linspace(0, 1, 6))
        qs = np.unique(qs)
        if len(qs) < 6:
            log(f"warning: {ds_name} LL has only {len(qs)-1} unique KL edges")
        bins = np.digitize(kl, qs[1:-1])  # 0..len(qs)-2
        n_bins = len(qs) - 1

        both_conf = (ps1 >= args.conf_thresh) & (pt1 >= args.conf_thresh)

        for metric in ("rkl", "fkl", "total"):
            v = diff[metric]
            for b in range(n_bins):
                for mval in (True, False):
                    m = ll & (bins == b) & (match == mval)
                    st = cell_stats(v, m, n_total, n_ll)
                    if st is None:
                        continue
                    st.update({
                        "dataset": ds_name, "metric": metric,
                        "stratum": "kl_quantile_x_top1match",
                        "kl_bin": BIN_NAMES[b] if b < len(BIN_NAMES) else f"Q{b+1}",
                        "kl_lo": float(qs[b]), "kl_hi": float(qs[b + 1]),
                        "top1match": bool(mval),
                    })
                    all_rows.append(st)
            # confidence table within LL
            for mval in (True, False):
                for cval in (True, False):
                    m = ll & (match == mval) & (both_conf == cval)
                    st = cell_stats(v, m, n_total, n_ll)
                    if st is None:
                        continue
                    st.update({
                        "dataset": ds_name, "metric": metric,
                        "stratum": "top1match_x_both_confident",
                        "top1match": bool(mval),
                        "both_confident": bool(cval),
                        "conf_thresh": args.conf_thresh,
                    })
                    conf_rows.append(st)
            # sensitivity: LL & rkl_base > threshold
            llf = ll & (rkl_base > args.rkl_filter)
            n_llf = int(llf.sum())
            for mval in (True, False):
                m = llf & (match == mval)
                st = cell_stats(v, m, n_total, max(n_llf, 1))
                if st is None:
                    continue
                st.update({
                    "dataset": ds_name, "metric": metric,
                    "stratum": "LL_rkl_gt_filter",
                    "rkl_filter": args.rkl_filter,
                    "top1match": bool(mval),
                    "n_ll_filtered": n_llf,
                })
                filt_rows.append(st)

        # ---- summary line ---------------------------------------------------
        v = diff["total"]
        ll_mean = v[ll].mean()
        conf_frac = both_conf[ll].mean()
        log(f"{ds_name}: n={n_total} LL={n_ll} ({100*n_ll/n_total:.1f}%) "
            f"LL mean {args.arm_a}-{args.arm_b} total={ll_mean:+.5f} "
            f"contrib={ll_mean*n_ll/n_total:+.5f} "
            f"both_conf(LL)={100*conf_frac:.1f}% "
            f"top1match(LL)={100*match[ll].mean():.1f}%")

    # ---- write CSVs --------------------------------------------------------
    def write(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

    write(out / "ll_kl_quantile_x_match.csv", all_rows,
          ["dataset", "metric", "stratum", "kl_bin", "kl_lo", "kl_hi",
           "top1match", "n", "frac_ll", "mean_diff", "contrib_ll",
           "contrib_total"])
    write(out / "ll_confidence.csv", conf_rows,
          ["dataset", "metric", "stratum", "top1match", "both_confident",
           "conf_thresh", "n", "frac_ll", "mean_diff", "contrib_ll",
           "contrib_total"])
    write(out / "ll_rkl_filter.csv", filt_rows,
          ["dataset", "metric", "stratum", "rkl_filter", "top1match",
           "n_ll_filtered", "n", "frac_ll", "mean_diff", "contrib_ll",
           "contrib_total"])
    summary = {"arm_a": args.arm_a, "arm_b": args.arm_b,
               "conf_thresh": args.conf_thresh,
               "rkl_filter": args.rkl_filter,
               "kl_quantile_x_match": all_rows,
               "confidence": conf_rows,
               "rkl_filtered": filt_rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- report ------------------------------------------------------------
    L = []
    A = L.append
    A(f"# LL 区域分层：`{args.arm_a} − {args.arm_b}`")
    A("")
    A("统一口径：**full-vocab 熵**，LL = `H_S ≤ 1 且 H_T ≤ 1`；"
      "主表不加 KL 过滤，敏感性表加 `RKL_base > "
      f"{args.rkl_filter}`。")
    A("")
    A("Δ = KL(base) − KL(arm)；contrast = Δ_a − Δ_b（正值 = a 更好）。"
      "`contrib_total = mean_diff × n / n_total`，"
      "`contrib_ll = mean_diff × n / n_LL`；"
      "`contrib_total` 对 LL 各格求和等于 LL 对数据集总体的贡献。")
    A("")
    A(f"`both_confident` = `ps1 ≥ {args.conf_thresh}` 且 "
      f"`pt1 ≥ {args.conf_thresh}`（学生/教师 top-1 概率都高）。")
    A("")

    for ds_name, d in datasets.items():
        n_total = len(d["hs_base"])
        hs = d["hs_base"].astype(np.float64)
        ht = d["ht_base"].astype(np.float64)
        ll = (hs <= 1.0) & (ht <= 1.0)
        n_ll = int(ll.sum())
        A(f"## {ds_name}（n={n_total}，LL={n_ll}，占 {100*n_ll/n_total:.1f}%）")
        A("")
        # top1match / confidence split
        A("### top1match × both_confident（total）")
        A("")
        A("| top1match | both_conf | n | 占 LL | mean Δtotal | contrib_total |")
        A("|---|---|---:|---:|---:|---:|")
        for r in conf_rows:
            if r["dataset"] != ds_name or r["metric"] != "total":
                continue
            A(f"| {r['top1match']} | {r['both_confident']} | {r['n']} "
              f"| {100*r['frac_ll']:.1f}% | {fmt(r['mean_diff'])} "
              f"| {fmt(r['contrib_total'])} |")
        A("")
        # KL quintile x match, total only
        A("### base KL 五分位 × top1match（total）")
        A("")
        A("| KL bin | KL range | match | n | 占 LL | mean Δtotal | contrib_total |")
        A("|---|---|---:|---:|---:|---:|---:|")
        for r in all_rows:
            if (r["dataset"] != ds_name or r["metric"] != "total"
                    or r["stratum"] != "kl_quantile_x_top1match"):
                continue
            A(f"| {r['kl_bin']} | [{r['kl_lo']:.4f}, {r['kl_hi']:.4f}] "
              f"| {r['top1match']} | {r['n']} | {100*r['frac_ll']:.1f}% "
              f"| {fmt(r['mean_diff'])} | {fmt(r['contrib_total'])} |")
        A("")
        # ΔRKL / ΔFKL by match (aggregate over KL bins)
        A("### ΔRKL / ΔFKL 按 top1match（total across KL bins）")
        A("")
        A("| top1match | n | mean ΔRKL | mean ΔFKL | mean Δtotal |")
        A("|---|---:|---:|---:|---:|")
        for mval in (True, False):
            rows_m = [r for r in all_rows
                      if r["dataset"] == ds_name
                      and r["stratum"] == "kl_quantile_x_top1match"
                      and r["top1match"] == mval]
            n = sum(r["n"] for r in rows_m if r["metric"] == "rkl")
            # weighted mean over KL bins
            vals = {}
            for metric in ("rkl", "fkl", "total"):
                sub = [r for r in rows_m if r["metric"] == metric]
                vals[metric] = sum(r["mean_diff"] * r["n"] for r in sub) / max(n, 1)
            A(f"| {mval} | {n} | {fmt(vals['rkl'])} | {fmt(vals['fkl'])} "
              f"| {fmt(vals['total'])} |")
        A("")
        # sensitivity
        A("### 敏感性：LL ∩ `RKL_base > "
          f"{args.rkl_filter}`（total）")
        A("")
        A("| top1match | n | 占过滤后 LL | mean Δtotal | contrib_total |")
        A("|---|---:|---:|---:|---:|")
        for r in filt_rows:
            if r["dataset"] != ds_name or r["metric"] != "total":
                continue
            A(f"| {r['top1match']} | {r['n']} | {100*r['frac_ll']:.1f}% "
              f"| {fmt(r['mean_diff'])} | {fmt(r['contrib_total'])} |")
        A("")

    A("## 判读")
    A("")
    A("- 若 `top1match=False`（师生 top-1 不同）的格贡献了 LL 总体差异的"
      "大部分，且其中 `both_conf=True` 的格更集中，则差异来自少数"
      "“两边都确信但选了不同词”的位置；")
    A("- 若 `top1match=True` 的格按位置数比例贡献、且各 KL 分位都接近，"
      "则差异是大量原本高度一致的位置各退一点。")
    A("- `contrib_total` 的符号/大小是相对数据集总体的；"
      "teacher 的 LL 贡献约 −0.0098 是本次要解释的目标。")
    (out / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
