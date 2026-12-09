#!/usr/bin/env python
"""Stratified held-out analysis for the balanced 4-quadrant experiment.

For each arm, held-out positions are grouped by how similar they are to the
arm's training distribution, and the RKL/FKL change is reported per group.

Similarity dimensions
---------------------
1. entropy quadrant at threshold 1: same quadrant as training vs other
2. entropy distance to the training quadrant box:
     0, (0, 0.25], (0.25, 0.5], (0.5, 1], >1
3. loss-KL percentile: held-out KL percentile in the arm's training KL
   distribution (RKL for RKL arms, FKL for FKL arms), binned
4. kNN distance to the arm's training positions in log10(RKL), log10(FKL)
   space (lower = more similar)
5. teacher-top1 match vs mismatch
6. base RKL/FKL bands

Inputs
------
--heldout-npz : output of ``eval_holdout_position_kl.py`` with columns
                ``rkl_base, fkl_base, rkl_<model>, fkl_<model>, hs_base,
                ht_base, top1match_base``
--train-npz   : ``tasks/balanced_quadrants_20261128/positions.npz`` with
                ``traj, pos, hs, ht, rkl, fkl`` and the arm flags
--config      : JSON mapping arm -> {model, flag, loss, quadrant}
--out-dir     : output directory

Outputs
-------
<out>/<arm>/summary.json
<out>/<arm>/REPORT_zh.md
<out>/SUMMARY_zh.md

Only numpy is required (no scipy/sklearn).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

QUADS = ("HH", "HL", "LH", "LL")

# loss -> (heldout base column, arm column prefix, train feature key)
LOSS_COL = {
    "rkl": ("rkl_base", "rkl_", "rkl"),
    "fkl": ("fkl_base", "fkl_", "fkl"),
}


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


def group_stats(mask, rb, ra, fb, fa, total_r, total_f):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    rd = rb[mask] - ra[mask]
    fd = fb[mask] - fa[mask]
    br, ar = float(rb[mask].mean()), float(ra[mask].mean())
    bf, af = float(fb[mask].mean()), float(fa[mask].mean())
    return {
        "n": n,
        "rkl_base": br,
        "rkl_arm": ar,
        "rkl_red": (br - ar) / br if br > 0 else 0.0,
        "rkl_median": q(rd, 0.5),
        "rkl_q25": q(rd, 0.25),
        "rkl_q75": q(rd, 0.75),
        "rkl_imp": float((rd > 1e-9).mean()),
        "rkl_wor": float((rd < -1e-9).mean()),
        "rkl_contrib": float(rd.sum() / total_r) if total_r != 0 else 0.0,
        "fkl_base": bf,
        "fkl_arm": af,
        "fkl_red": (bf - af) / bf if bf > 0 else 0.0,
        "fkl_median": q(fd, 0.5),
        "fkl_q25": q(fd, 0.25),
        "fkl_q75": q(fd, 0.75),
        "fkl_imp": float((fd > 1e-9).mean()),
        "fkl_wor": float((fd < -1e-9).mean()),
        "fkl_contrib": float(fd.sum() / total_f) if total_f != 0 else 0.0,
    }


def pct(x):
    return f"{100.0 * x:+.1f}%"


def effect(rec, kind):
    """Relative drop for meaningful base; absolute median change otherwise."""
    base = rec[f"{kind}_base"]
    if base < 0.1:
        return f"Δ{rec[f'{kind}_median']:+.4f}"
    return pct(rec[f"{kind}_red"])


def fmt_kind(rec, kind):
    if rec["n"] == 0:
        return "0 | - | - | - | - | - |"
    if kind == "rkl":
        return (f"{rec['n']:,} | {rec['rkl_base']:.4f} → {rec['rkl_arm']:.4f} | "
                f"{effect(rec, 'rkl')} | {rec['rkl_median']:+.4f} "
                f"[{rec['rkl_q25']:+.4f}, {rec['rkl_q75']:+.4f}] | "
                f"{100*rec['rkl_imp']:.1f}% / {100*rec['rkl_wor']:.1f}% | "
                f"{100*rec['rkl_contrib']:+.1f}%")
    return (f"{rec['n']:,} | {rec['fkl_base']:.4f} → {rec['fkl_arm']:.4f} | "
            f"{effect(rec, 'fkl')} | {rec['fkl_median']:+.4f} "
            f"[{rec['fkl_q25']:+.4f}, {rec['fkl_q75']:+.4f}] | "
            f"{100*rec['fkl_imp']:.1f}% / {100*rec['fkl_wor']:.1f}% | "
            f"{100*rec['fkl_contrib']:+.1f}%")


HEADER = ("| 分组 | n | base → arm | 均值降幅 | 逐位置中位变化 [IQR] | "
          "改善 / 恶化 | 贡献 |\n|---|---:|---:|---:|---:|---:|---:|")


def quadrant_masks(hs, ht):
    return {
        "HH": (hs >= 1) & (ht >= 1),
        "HL": (hs >= 1) & (ht < 1),
        "LH": (hs < 1) & (ht >= 1),
        "LL": (hs < 1) & (ht < 1),
    }


def entropy_distance(quad, hs, ht):
    if quad == "HH":
        return np.maximum(1 - hs, 0) + np.maximum(1 - ht, 0)
    if quad == "HL":
        return np.maximum(1 - hs, 0) + np.maximum(ht - 1, 0)
    if quad == "LH":
        return np.maximum(hs - 1, 0) + np.maximum(1 - ht, 0)
    return np.maximum(hs - 1, 0) + np.maximum(ht - 1, 0)


def knn_distance(Xq, Xr, k, chunk=2048):
    """Distance to the k-th nearest training point (numpy only)."""
    k = min(k, len(Xr))
    Xq = Xq.astype(np.float32)
    Xr = Xr.astype(np.float32)
    rr = (Xr * Xr).sum(1)
    out = np.empty(len(Xq), np.float32)
    for s in range(0, len(Xq), chunk):
        x = Xq[s:s + chunk]
        d2 = (x * x).sum(1)[:, None] + rr[None, :] - 2.0 * (x @ Xr.T)
        np.maximum(d2, 0, out=d2)
        part = np.partition(d2, k - 1, axis=1)[:, k - 1]
        out[s:s + chunk] = np.sqrt(part)
    return out


def feature_matrix(rkl, fkl):
    return np.stack([np.log10(np.maximum(rkl, 1e-6)),
                     np.log10(np.maximum(fkl, 1e-6))], axis=1)


def bin_labels(values, edges, labels):
    idx = np.digitize(values, edges[1:-1], right=False)
    return {lab: idx == i for i, lab in enumerate(labels)}


def add_group(groups, name, mask, rb, ra, fb, fa, total_r, total_f):
    groups[name] = group_stats(mask, rb, ra, fb, fa, total_r, total_f)


def analyze_arm(arm, cfg, heldout, train, out_dir, knn_k):
    model = cfg["model"]
    flag = cfg["flag"]
    loss = cfg["loss"]
    quad = cfg["quadrant"]
    primary = LOSS_COL[loss][0].replace("_base", "")  # rkl or fkl

    rb = heldout["rkl_base"].astype(np.float64)
    ra = heldout[f"rkl_{model}"].astype(np.float64)
    fb = heldout["fkl_base"].astype(np.float64)
    fa = heldout[f"fkl_{model}"].astype(np.float64)
    hs = heldout["hs_base"].astype(np.float64)
    ht = heldout["ht_base"].astype(np.float64)
    top1 = heldout["top1match_base"].astype(bool) if "top1match_base" in heldout else None
    n = len(rb)
    total_r = float((rb - ra).sum())
    total_f = float((fb - fa).sum())

    groups = {}
    add_group(groups, "总体", np.ones(n, bool), rb, ra, fb, fa, total_r, total_f)

    # 1) entropy quadrants
    qm = quadrant_masks(hs, ht)
    for qname in QUADS:
        add_group(groups, f"象限 {qname}", qm[qname], rb, ra, fb, fa, total_r, total_f)
    add_group(groups, f"同象限 {quad}", qm[quad], rb, ra, fb, fa, total_r, total_f)
    add_group(groups, f"其他象限", ~qm[quad], rb, ra, fb, fa, total_r, total_f)

    # 2) entropy distance to the training quadrant box
    dist = entropy_distance(quad, hs, ht)
    dist_bins = {
        "d=0（象限内）": dist == 0,
        "0<d≤0.25": (dist > 0) & (dist <= 0.25),
        "0.25<d≤0.5": (dist > 0.25) & (dist <= 0.5),
        "0.5<d≤1": (dist > 0.5) & (dist <= 1.0),
        "d>1": dist > 1.0,
    }
    for name, m in dist_bins.items():
        add_group(groups, name, m, rb, ra, fb, fa, total_r, total_f)

    # 3) loss-KL percentile in the arm's training distribution
    train_flag = train[flag].astype(bool)
    train_kl = train[LOSS_COL[loss][2]][train_flag].astype(np.float64)
    held_kl = rb if loss == "rkl" else fb
    sorted_kl = np.sort(train_kl)
    pctile = 100.0 * np.searchsorted(sorted_kl, held_kl, side="right") / len(sorted_kl)
    pct_bins = {
        "pct<5（低于训练分布）": pctile < 5,
        "5≤pct<25": (pctile >= 5) & (pctile < 25),
        "25≤pct≤75（训练分布中部）": (pctile >= 25) & (pctile <= 75),
        "75<pct≤95": (pctile > 75) & (pctile <= 95),
        "pct>95（高于训练分布）": pctile > 95,
    }
    for name, m in pct_bins.items():
        add_group(groups, name, m, rb, ra, fb, fa, total_r, total_f)

    # 4) kNN distance to the arm's training positions
    Xtr = feature_matrix(train["rkl"][train_flag].astype(np.float64),
                         train["fkl"][train_flag].astype(np.float64))
    Xhe = feature_matrix(rb, fb)
    mu = np.concatenate([Xtr, Xhe]).mean(0)
    sd = np.concatenate([Xtr, Xhe]).std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xhe = (Xhe - mu) / sd
    dk = knn_distance(Xhe, Xtr, knn_k)
    qs = np.quantile(dk, [0.2, 0.4, 0.6, 0.8])
    knn_idx = np.digitize(dk, qs, right=False)  # 0..4, all positions assigned
    knn_labels = ["Q1（最相似）", "Q2", "Q3", "Q4", "Q5（最不相似）"]
    knn_bins = {lab: knn_idx == i for i, lab in enumerate(knn_labels)}
    for name, m in knn_bins.items():
        add_group(groups, name, m, rb, ra, fb, fa, total_r, total_f)

    # 5) top1 match
    if top1 is not None:
        add_group(groups, "top1 一致", top1, rb, ra, fb, fa, total_r, total_f)
        add_group(groups, "top1 不一致", ~top1, rb, ra, fb, fa, total_r, total_f)

    # 6) base KL bands
    for name, m in {
        "base RKL>1": rb > 1.0,
        "base RKL 0.2-1": (rb >= 0.2) & (rb <= 1.0),
        "base RKL<0.2": rb < 0.2,
        "base FKL>1": fb > 1.0,
        "base FKL 0.2-1": (fb >= 0.2) & (fb <= 1.0),
        "base FKL<0.2": fb < 0.2,
    }.items():
        add_group(groups, name, m, rb, ra, fb, fa, total_r, total_f)

    # target-similar: same quadrant and loss-relevant KL > 0.2
    target = qm[quad] & ((rb > 0.2) if loss == "rkl" else (fb > 0.2))
    add_group(groups, "目标相似（同象限+KL>0.2）", target, rb, ra, fb, fa, total_r, total_f)
    add_group(groups, "非目标", ~target, rb, ra, fb, fa, total_r, total_f)

    # per-trajectory
    traj = heldout["traj"].astype(np.int32)
    per_traj = []
    for t in np.unique(traj):
        m = traj == t
        st = group_stats(m, rb, ra, fb, fa, total_r, total_f)
        st["traj"] = int(t)
        per_traj.append(st)

    summary = {
        "arm": arm,
        "model": model,
        "flag": flag,
        "loss": loss,
        "quadrant": quad,
        "primary_metric": primary,
        "n_positions": n,
        "knn_k": knn_k,
        "groups": groups,
        "per_trajectory": per_traj,
        "knn_quintile_edges": [float(x) for x in qs],
    }
    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Markdown report
    lines = [
        f"# {arm}：held-out 分层分析",
        "",
        f"- 模型列：`{model}`；训练区域：{quad}；loss：{loss}；训练位置：{int(train_flag.sum()):,}",
        f"- held-out 位置：{n:,}",
        f"- kNN：训练集上的 10 近邻距离（log10 RKL, log10 FKL，标准化）；"
        f"分位点 {', '.join(f'{x:.3f}' for x in qs)}",
        "- base 均值 <0.1 的组，均值降幅列显示绝对中位变化 Δ，避免小基数放大百分比。",
        "",
        "## 0. 总体",
        "",
        HEADER,
        f"| 总体（RKL） | {fmt_kind(groups['总体'], 'rkl')}",
        f"| 总体（FKL） | {fmt_kind(groups['总体'], 'fkl')}",
        "",
        "## 1. 按目标相似度",
        "",
        HEADER,
    ]
    for name in ["目标相似（同象限+KL>0.2）", "非目标", f"同象限 {quad}", "其他象限"]:
        if name in groups:
            lines.append(f"| {name}（RKL） | {fmt_kind(groups[name], 'rkl')}")
            lines.append(f"| {name}（FKL） | {fmt_kind(groups[name], 'fkl')}")
    lines += ["", "## 2. 按到训练象限的熵距离", "", HEADER]
    for name in dist_bins:
        lines.append(f"| {name}（RKL） | {fmt_kind(groups[name], 'rkl')}")
        lines.append(f"| {name}（FKL） | {fmt_kind(groups[name], 'fkl')}")
    lines += ["", "## 3. 按 loss-KL 在训练分布中的百分位", "", HEADER]
    for name in pct_bins:
        lines.append(f"| {name}（RKL） | {fmt_kind(groups[name], 'rkl')}")
        lines.append(f"| {name}（FKL） | {fmt_kind(groups[name], 'fkl')}")
    lines += ["", "## 4. 按到训练集的 kNN 距离（Q1 最相似 → Q5 最不相似）", "", HEADER]
    for name in knn_bins:
        lines.append(f"| {name}（RKL） | {fmt_kind(groups[name], 'rkl')}")
        lines.append(f"| {name}（FKL） | {fmt_kind(groups[name], 'fkl')}")
    if top1 is not None:
        lines += ["", "## 5. top1 一致与否", "", HEADER]
        for name in ["top1 一致", "top1 不一致"]:
            lines.append(f"| {name}（RKL） | {fmt_kind(groups[name], 'rkl')}")
            lines.append(f"| {name}（FKL） | {fmt_kind(groups[name], 'fkl')}")
    lines += ["", "## 6. 逐轨迹", "",
              f"- RKL 改善轨迹数：{sum(1 for r in per_traj if r['n'] and r['rkl_red'] > 0)}/{len(per_traj)}",
              f"- FKL 改善轨迹数：{sum(1 for r in per_traj if r['n'] and r['fkl_red'] > 0)}/{len(per_traj)}"]
    (arm_dir / "REPORT_zh.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-npz", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--knn-k", type=int, default=10)
    args = ap.parse_args()

    heldout = np.load(args.heldout_npz)
    train = np.load(args.train_npz)
    cfg = json.load(open(args.config))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for arm, rec in cfg["arms"].items():
        model_col = f"rkl_{rec['model']}"
        if model_col not in heldout:
            print(f"skip {arm}: missing column {model_col}")
            continue
        print(f"[analyze] {arm}")
        summaries[arm] = analyze_arm(arm, rec, heldout, train, out_dir, args.knn_k)

    # Combined summary: similar vs dissimilar for the loss-relevant metric.
    lines = [
        "# Held-out 分层汇总：分布相似的位置是否更容易受影响",
        "",
        "每格为 loss-relevant KL 的均值降幅：RKL 臂看 RKL，FKL 臂看 FKL。",
        "base 均值 <0.1 的组显示绝对中位变化 Δ，避免小基数把百分比放大。",
        "",
        "| arm | loss | 总体 | 同象限 | 其他象限 | kNN Q1 | kNN Q5 | KL pct 25-75 | KL pct 尾 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in summaries.items():
        g = s["groups"]
        kind = s["loss"]
        quad = s["quadrant"]

        def val(name):
            rec = g.get(name)
            if not rec or not rec.get("n"):
                return "-"
            base = rec[f"{kind}_base"]
            if base < 0.1:
                return f"Δ{rec[f'{kind}_median']:+.3f}"
            return pct(rec[f"{kind}_red"])

        lines.append(
            f"| {arm} | {kind} | {val('总体')} | {val(f'同象限 {quad}')} | "
            f"{val('其他象限')} | {val('Q1（最相似）')} | {val('Q5（最不相似）')} | "
            f"{val('25≤pct≤75（训练分布中部）')} | "
            f"{val('pct<5（低于训练分布）')} / {val('pct>95（高于训练分布）')} |"
        )
    lines += [
        "",
        "## 读法",
        "",
        "- 如果“同象限 / kNN Q1 / KL 中部”的降幅明显大于“其他象限 / Q5 / 尾部”，"
        "说明分布相似的位置更容易被训练影响。",
        "- 如果各组的差异很小，说明训练影响是全局的，或者 held-out 与训练分布的重叠不足。",
        "- 逐位置的详细表格在 `<out>/<arm>/REPORT_zh.md`。",
    ]
    (out_dir / "SUMMARY_zh.md").write_text("\n".join(lines) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir/'SUMMARY_zh.md'}")


if __name__ == "__main__":
    main()
