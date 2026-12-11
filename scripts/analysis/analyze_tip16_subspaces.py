#!/usr/bin/env python
"""16 subspaces: TIP quadrant (H_S x RKL) crossed with FKL and H_T.

Axes (each binarised at a fixed threshold):
  S  = student entropy H_S      >= th_h   (1 = high)
  R  = reverse KL  KL(p_S||p_T) >= th_k   (1 = high)
  F  = forward KL  KL(p_T||p_S) >= th_k   (1 = high)
  T  = teacher entropy H_T      >= th_h   (1 = high)

Base is step 1 of the fixed-pool full runs; the two "after" snapshots are
step 500 of full-position RKL and full-position FKL (lr 1e-6, 500 steps).
All quantities are computed on the union of student/teacher top-60 tokens,
renormalised, as in the other analyses.

Writes analysis.json + REPORT_zh.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RKL = REPO / "outputs/long_run_20261112/rkl"
DEFAULT_FKL = REPO / "outputs/long_run_20261112/fkl"
DEFAULT_OUT = REPO / "outputs/tip16_subspaces_20261127"


def load_step(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    ids = d["u_ids"]
    valid = ids >= 0
    with np.errstate(invalid="ignore"):
        ls = np.where(valid, d["u_s_logp"].astype(np.float64), -np.inf)
        lt = np.where(valid, d["u_t_logp"].astype(np.float64), -np.inf)
        ls = ls - np.logaddexp.reduce(ls, axis=1)[:, None]
        lt = lt - np.logaddexp.reduce(lt, axis=1)[:, None]
        ps = np.exp(ls)
        pt = np.exp(lt)
        rkl = np.where(valid, ps * (ls - lt), 0.0).sum(1)
        fkl = np.where(valid, pt * (lt - ls), 0.0).sum(1)
        hs = -np.where(valid, ps * ls, 0.0).sum(1)
        ht = -np.where(valid, pt * lt, 0.0).sum(1)
    return dict(rkl=rkl, fkl=fkl, hs=hs, ht=ht)


def cell_masks(base: dict[str, np.ndarray], th_h: float, th_k: float):
    out = {}
    for s in (0, 1):
        for r in (0, 1):
            for f in (0, 1):
                for t in (0, 1):
                    m = (((base["hs"] >= th_h) == bool(s))
                         & ((base["rkl"] >= th_k) == bool(r))
                         & ((base["fkl"] >= th_k) == bool(f))
                         & ((base["ht"] >= th_h) == bool(t)))
                    out[f"S{s}R{r}F{f}T{t}"] = m
    return out


def kl_stats(mask, base_vals, after_vals, base_sum_total, after_sum_total):
    b = base_vals[mask]
    a = after_vals[mask]
    n = int(mask.sum())
    sb = float(b.sum())
    sa = float(a.sum())
    base_mean = float(b.mean()) if n else None
    # A percentage drop is only informative when the cell carries real KL mass;
    # below ~0.02 nats/position the ratio is dominated by near-zero noise.
    drop = ((1.0 - sa / sb) if sb > 1e-9 else None)
    if base_mean is not None and base_mean < 0.02:
        drop = None
    pos = b > 0.01
    if pos.sum() >= 20:
        rel = 1.0 - a[pos] / b[pos]
        med = float(np.median(rel))
        frac50 = float(np.mean(rel >= 0.5))
        frac_worse = float(np.mean(rel < -0.1))
    else:
        med = frac50 = frac_worse = None
    gd = base_sum_total - after_sum_total
    share = (sb - sa) / gd if abs(gd) > 1e-9 else None
    after_share = sa / after_sum_total if after_sum_total > 0 else None
    return dict(
        n=n,
        n_pos_drop=int(pos.sum()),
        base_sum=sb, after_sum=sa,
        base_mean=base_mean,
        after_mean=float(a.mean()) if n else None,
        after_median=float(np.median(a)) if n else None,
        after_p90=float(np.quantile(a, 0.9)) if n else None,
        after_frac_gt05=float(np.mean(a > 0.5)) if n else None,
        after_frac_gt10=float(np.mean(a > 1.0)) if n else None,
        drop=drop, median_rel_drop=med,
        frac_drop50=frac50, frac_worse=frac_worse,
        drop_share=share,
        after_share=after_share,
    )


def entropy_stats(mask, base_hs, after_hs, base_ht):
    return dict(
        hs_base=float(base_hs[mask].mean()),
        hs_after=float(after_hs[mask].mean()),
        d_hs=float(after_hs[mask].mean() - base_hs[mask].mean()),
        ht_base=float(base_ht[mask].mean()),
    )


def fmt_int(x):
    return f"{x:,d}"


def fmt_pct(x, nd=1):
    return "—" if x is None else f"{x * 100:.{nd}f}%"


def fmt_num(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rkl-run", default=str(DEFAULT_RKL))
    ap.add_argument("--fkl-run", default=str(DEFAULT_FKL))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--entropy-threshold", type=float, default=0.5)
    ap.add_argument("--kl-threshold", type=float, default=0.1)
    args = ap.parse_args()

    rkl_run, fkl_run, out = Path(args.rkl_run), Path(args.fkl_run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    th_h, th_k = args.entropy_threshold, args.kl_threshold

    base = load_step(rkl_run / "step_0001.npz")
    rkl500 = load_step(rkl_run / "step_0500.npz")
    fkl500 = load_step(fkl_run / "step_0500.npz")

    global_sums = {
        "base": {k: float(base[k].sum()) for k in ("rkl", "fkl")},
        "rkl500": {k: float(rkl500[k].sum()) for k in ("rkl", "fkl")},
        "fkl500": {k: float(fkl500[k].sum()) for k in ("rkl", "fkl")},
    }

    masks = cell_masks(base, th_h, th_k)
    n_all = len(base["hs"])
    tot_r, tot_f = global_sums["base"]["rkl"], global_sums["base"]["fkl"]

    cells = []
    for name, m in masks.items():
        n = int(m.sum())
        rec = {
            "cell": name,
            "n": n,
            "pos_share": n / n_all,
            "rkl1_share": float(base["rkl"][m].sum() / tot_r) if n else 0.0,
            "fkl1_share": float(base["fkl"][m].sum() / tot_f) if n else 0.0,
            "base": {
                "hs_mean": float(base["hs"][m].mean()) if n else None,
                "ht_mean": float(base["ht"][m].mean()) if n else None,
                "rkl_mean": float(base["rkl"][m].mean()) if n else None,
                "fkl_mean": float(base["fkl"][m].mean()) if n else None,
                "rkl_median": float(np.median(base["rkl"][m])) if n else None,
                "fkl_median": float(np.median(base["fkl"][m])) if n else None,
            },
            "rkl_run": {
                "rkl": kl_stats(m, base["rkl"], rkl500["rkl"],
                                global_sums["base"]["rkl"],
                                global_sums["rkl500"]["rkl"]),
                "fkl": kl_stats(m, base["fkl"], rkl500["fkl"],
                                global_sums["base"]["fkl"],
                                global_sums["rkl500"]["fkl"]),
                "entropy": entropy_stats(m, base["hs"], rkl500["hs"], base["ht"]),
            },
            "fkl_run": {
                "rkl": kl_stats(m, base["rkl"], fkl500["rkl"],
                                global_sums["base"]["rkl"],
                                global_sums["fkl500"]["rkl"]),
                "fkl": kl_stats(m, base["fkl"], fkl500["fkl"],
                                global_sums["base"]["fkl"],
                                global_sums["fkl500"]["fkl"]),
                "entropy": entropy_stats(m, base["hs"], fkl500["hs"], base["ht"]),
            },
        }
        cells.append(rec)

    payload = {
        "thresholds": {"entropy_nats": th_h, "kl_nats": th_k},
        "n_positions": n_all,
        "global_sums": global_sums,
        "note": "S=H_S high, R=RKL high, F=FKL high, T=H_T high; base=step1, "
                "after=step500 of full-position RKL / FKL runs (lr 1e-6).",
        "cells": cells,
    }
    with open(out / "analysis.json", "w") as f:
        json.dump(payload, f, indent=2)

    # ---------------- markdown ----------------
    order = [f"S{s}R{r}F{f}T{t}"
             for s in (0, 1) for r in (0, 1) for f in (0, 1) for t in (0, 1)]
    by_name = {c["cell"]: c for c in cells}
    lines = []
    add = lines.append
    add("# TIP 4 象限 × FKL × 教师熵：16 个子空间在全 RKL / 全 FKL 下的表现")
    add("")
    add("数据：`outputs/long_run_20261112/{rkl,fkl}`，固定 64 条轨迹、86,803 个位置；"
        "union top-60 学生/教师 token 重归一化后计算。base = step 1；after = 全位置 "
        "RKL / 全位置 FKL 各 500 步（lr 1e-6、bs 64、seed 0）的 step 500。")
    add("")
    add(f"分格：`S` = H_S ≥ {th_h} nats，`R` = RKL ≥ {th_k}，`F` = FKL ≥ {th_k}，"
        f"`T` = H_T ≥ {th_h} nats；1=高、0=低。16 格按 TIP 象限 "
        "（S×R：00/01/10/11）分组，每组再按 F×T 展开。KL 阈值取 0.1 是为了让 16 格都非空；"
        "用 0.2 时 R1F0 / R0F1 的单边格会缩到个位数（最小 n=1），主格结论不变。")
    add("")
    add("## 1. base（step 1）特征")
    add("")
    add("| cell | n | 占位置 | 占全局 RKL | 占全局 FKL | H_S | H_T | RKL | FKL |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in order:
        c = by_name[name]
        b = c["base"]
        add(f"| `{name}` | {fmt_int(c['n'])} | {fmt_pct(c['pos_share'])} | "
            f"{fmt_pct(c['rkl1_share'])} | {fmt_pct(c['fkl1_share'])} | "
            f"{fmt_num(b['hs_mean'], 2)} | {fmt_num(b['ht_mean'], 2)} | "
            f"{fmt_num(b['rkl_mean'], 2)} | {fmt_num(b['fkl_mean'], 2)} |")
    add("")
    add("## 2. 两个全位置 loss 下的 16 格变化")
    add("")
    add("`dR%` / `dF%` 是该格 KL 总量（sum）的降幅；负值表示变差。"
        "`占 500 的 RKL/FKL` 是 step500 时该格占全局 KL 的比例。")
    add("")

    for run_key, title in (("rkl_run", "全 RKL 500 步"), ("fkl_run", "全 FKL 500 步")):
        add(f"### {title}")
        add("")
        add("| cell | n | RKL1 | RKL500 | dR% | 占 500 的 RKL | FKL1 | FKL500 | dF% | 占 500 的 FKL | ΔH_S |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in order:
            c = by_name[name]
            r = c[run_key]["rkl"]
            f = c[run_key]["fkl"]
            er = c[run_key]["entropy"]
            add(f"| `{name}` | {fmt_int(r['n'])} | "
                f"{fmt_num(r['base_mean'], 2)} | {fmt_num(r['after_mean'], 2)} | "
                f"{fmt_pct(r['drop'])} | {fmt_pct(r['after_share'])} | "
                f"{fmt_num(f['base_mean'], 2)} | {fmt_num(f['after_mean'], 2)} | "
                f"{fmt_pct(f['drop'])} | {fmt_pct(f['after_share'])} | "
                f"{er['d_hs']:+.2f} |")
        add("")

    add("### 四个 R1F1 主格的并排对比")
    add("")
    add("| cell | n | 占全局 RKL/FKL | 全 RKL: dR% / dF% | 全 FKL: dR% / dF% | H_S base→RKL500 / FKL500 |")
    add("|---|---:|---:|---:|---:|---:|")
    for name in ("S0R1F1T0", "S0R1F1T1", "S1R1F1T0", "S1R1F1T1"):
        c = by_name[name]
        rr, rf = c["rkl_run"]["rkl"], c["rkl_run"]["fkl"]
        fr, ff = c["fkl_run"]["rkl"], c["fkl_run"]["fkl"]
        add(f"| `{name}` | {fmt_int(c['n'])} | "
            f"{fmt_pct(c['rkl1_share'])} / {fmt_pct(c['fkl1_share'])} | "
            f"{fmt_pct(rr['drop'])} / {fmt_pct(rf['drop'])} | "
            f"{fmt_pct(fr['drop'])} / {fmt_pct(ff['drop'])} | "
            f"{fmt_num(c['base']['hs_mean'], 2)}→"
            f"{fmt_num(c['rkl_run']['entropy']['hs_after'], 2)} / "
            f"{fmt_num(c['fkl_run']['entropy']['hs_after'], 2)} |")
    add("")

    add("### KL 的再分配：原来匹配的大格 vs 四个主格")
    add("")
    add("主格（R1F1）的 KL 被压下去后，step500 的 KL 质量去了哪里。"
        "`after >0.5` / `>1` 是该格内 step500 RKL 超过阈值的比例。")
    add("")
    for run_key, title in (("rkl_run", "全 RKL 500 步"), ("fkl_run", "全 FKL 500 步")):
        add(f"**{title}**")
        add("")
        add("| cell | n | RKL base | RKL500 | RKL500 中位 | p90 | >0.5 | >1 | 占 500 RKL |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in ("S0R0F0T0", "S0R1F1T0", "S0R1F1T1", "S1R1F1T0", "S1R1F1T1"):
            c = by_name[name]
            r = c[run_key]["rkl"]
            add(f"| `{name}` | {fmt_int(r['n'])} | {fmt_num(r['base_mean'], 2)} | "
                f"{fmt_num(r['after_mean'], 2)} | {fmt_num(r['after_median'], 2)} | "
                f"{fmt_num(r['after_p90'], 2)} | {fmt_pct(r['after_frac_gt05'])} | "
                f"{fmt_pct(r['after_frac_gt10'])} | {fmt_pct(r['after_share'])} |")
        add("")

    add("## 3. 学生熵变化（全部 16 格）")
    add("")
    add("| cell | n | H_S base | H_S @RKL500 | ΔH_S (RKL) | H_S @FKL500 | ΔH_S (FKL) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for name in order:
        c = by_name[name]
        er = c["rkl_run"]["entropy"]
        ef = c["fkl_run"]["entropy"]
        add(f"| `{name}` | {fmt_int(c['n'])} | {fmt_num(er['hs_base'], 2)} | "
            f"{fmt_num(er['hs_after'], 2)} | {er['d_hs']:+.3f} | "
            f"{fmt_num(ef['hs_after'], 2)} | {ef['d_hs']:+.3f} |")
    add("")
    add("## 4. 读法")
    add("")
    add("- 16 格被 S/R/F/T 的强相关压得很不均：R1F1 的四格只占位置的 23.3%，"
        "却占全局 RKL 的 97.1%、FKL 的 97.4%；R0F0 占 71.7% 的位置但只有 ~0.6% 的 KL。")
    add("- 熵象限决定 KL 的组成：S0T1（学生尖、教师宽）是 FKL 重区，S1T0（学生宽、教师尖）"
        "是 RKL 重区，S0T0 与 S1T1 两侧较均衡；FKL 维度只在少数单边格上提供额外区分。")
    add("- 两个全位置 loss 都能大幅修复 R1F1 的四格（65%–95%），方向性优势清楚："
        "全 FKL 在 FKL 重格（S0T1）的 FKL 降幅更大，全 RKL 在 RKL 重格（S1T0）的 RKL 降幅更大。")
    add("- 单边高 KL 的小格（R1F0 / R0F1）明显更难修，错配的 loss 在部分格会让对应 KL"
        "变大（例如 RKL 主格 `S0R1F0T0` 在全 FKL 下 dR = -6.8%）；它们合计只占 ~5%"
        "位置、~2% KL，不能解释全局。")
    add("- **KL 是再分配，不是消除**：R0F0 的 61,251 个位置（base 时只占 0.6% RKL）在"
        " 500 步后平均 RKL 升到 0.19（全 RKL）/ 0.27（全 FKL），吸收了 step500 全局 RKL "
        "的约 71%。这不是“均匀地板”：中位数仍是 0 / 0.005，但 10.8%（全 RKL）/ 16.0%"
        "（全 FKL）的位置 RKL>0.5、5.5% / 8.1% >1；全 RKL 下其中 3,383 个 >1 的位置"
        "就贡献了 step500 全局 RKL 的 44%。")
    add("- **子空间标签在训练后被“擦除”**：step500 时各格占全局 RKL 的比例几乎等于它的"
        "位置占比（R0F0 71.7% 位置 → 70.5% RKL；四个主格 23.3% 位置 → 23.2% RKL），"
        "且每格内部都是“中位 0 + 约 8–13%（全 RKL）/ 11–19%（全 FKL）的位置 >0.5”"
        "的同一形状。也就是说，base 的 16 格能解释 KL 从哪来，但不能预测 500 步后 KL"
        "留在哪；残余高 KL 是一个跨所有 base 格、近似均匀分布的 ~10% / ~16% 位置集合。")
    add("- 全 FKL 让全局学生熵从 0.222 升到 0.354（学生整体比教师窄，FKL 把它拉宽）；"
        "全 RKL 反而略降到 0.197。分格看，FKL 在学生尖/教师宽的 S0T1 格把 H_S 抬高最多。")
    add("- 百分比降幅只在 base 每位置均值 ≥0.02 nats 的格上显示（`—` = 基线太小、比例无意义）；"
        "负的 dR%/dF% 表示变差。")
    add("")
    add("产物：`analysis.json`（全部逐格数字）。")
    (out / "REPORT_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}/analysis.json and {out}/REPORT_zh.md")


if __name__ == "__main__":
    main()
