#!/usr/bin/env python
"""Can full-position RKL repair the FKL-dominant region?

Reference: outputs/long_run_20261112/rkl (full RKL, 500 steps).
FKL-dom defined at step 1: FKL >= 0.1 and FKL > 3 * RKL.

Outputs JSON + Chinese markdown report.
"""
import json
import os

import numpy as np

REPO = "/root/autodl-tmp/OPSD_OnPolicyDistillation"
REF = f"{REPO}/outputs/long_run_20261112/rkl"
OUT = f"{REPO}/outputs/fkl_rkl_regions_20261118"
os.makedirs(OUT, exist_ok=True)

STEPS = [1, 8, 16, 24, 32, 40, 48, 56, 64, 80, 88, 96, 104, 120,
         160, 200, 240, 296, 360, 400, 448, 500]
A, RATIO = 0.1, 3.0


def load(step):
    d = np.load(f"{REF}/step_{step:04d}.npz")
    ids = d["u_ids"]
    sl = d["u_s_logp"].astype(np.float64)
    tl = d["u_t_logp"].astype(np.float64)
    m = ids >= 0
    ps = np.where(m, np.exp(sl), 0.0)
    pt = np.where(m, np.exp(tl), 0.0)
    ps /= np.maximum(ps.sum(1, keepdims=True), 1e-300)
    pt /= np.maximum(pt.sum(1, keepdims=True), 1e-300)
    ls = np.where(m, np.log(np.maximum(ps, 1e-300)), 0.0)
    lt = np.where(m, np.log(np.maximum(pt, 1e-300)), 0.0)
    rkl = (ps * (ls - lt)).sum(1)
    fkl = (pt * (lt - ls)).sum(1)
    hs = -(ps * ls).sum(1)
    ht = -(pt * lt).sum(1)
    s1 = ps.argmax(1)
    t1 = pt.argmax(1)
    ar = np.arange(len(ps))
    cov_t_s = (pt * (ps > 0.05)).sum(1)
    cov_s_t = (ps * (pt > 0.05)).sum(1)
    keys = []
    for t, L in zip(d["traj_indices_all"], d["lengths_all"]):
        keys.extend((int(t), p) for p in range(int(L)))
    return dict(
        keys=keys, rkl=rkl, fkl=fkl, hs=hs, ht=ht,
        top1=(s1 == t1), ps1=ps.max(1), pt1=pt.max(1),
        ps_at_t1=ps[ar, t1], pt_at_s1=pt[ar, s1],
        covT=cov_t_s, covS=cov_s_t,
        overlap=np.minimum(ps, pt).sum(1),
        nS5=(ps > 0.05).sum(1), nT5=(pt > 0.05).sum(1),
    )


def align(base, other):
    bmap = {k: i for i, k in enumerate(other["keys"])}
    order = np.array([bmap[k] for k in base["keys"]])
    out = {}
    for k, v in other.items():
        if isinstance(v, np.ndarray) and len(v) == len(order):
            out[k] = v[order]
        else:
            out[k] = v
    return out


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    a = load(1)
    fdom = (a["fkl"] >= A) & (a["fkl"] > RATIO * a["rkl"])
    idx = np.where(fdom)[0]
    n = len(idx)

    traj = []
    b = None
    for st in STEPS:
        b = align(a, load(st))
        fnow = (b["fkl"] >= A) & (b["fkl"] > RATIO * b["rkl"])
        traj.append({
            "step": st,
            "rkl_mean": float(b["rkl"][fdom].mean()),
            "fkl_mean": float(b["fkl"][fdom].mean()),
            "hs_mean": float(b["hs"][fdom].mean()),
            "ht_mean": float(b["ht"][fdom].mean()),
            "covT_mean": float(b["covT"][fdom].mean()),
            "covS_mean": float(b["covS"][fdom].mean()),
            "top1match": float(b["top1"][fdom].mean()),
            "n_still_fkl_dom": int(fnow[fdom].sum()),
            "rkl_share": float(b["rkl"][fdom].sum() / b["rkl"].sum()),
            "fkl_share": float(b["fkl"][fdom].sum() / b["fkl"].sum()),
        })

    b = align(a, load(500))
    rr = (a["rkl"][fdom] - b["rkl"][fdom]) / a["rkl"][fdom]
    rf = (a["fkl"][fdom] - b["fkl"][fdom]) / a["fkl"][fdom]

    fnow = (b["fkl"] >= A) & (b["fkl"] > RATIO * b["rkl"])
    rnow = (b["rkl"] >= A) & (b["rkl"] > RATIO * b["fkl"])
    bhigh = (b["rkl"] >= A) & (b["fkl"] >= A) & ~fnow & ~rnow

    tot_r_drop = a["rkl"].sum() - b["rkl"].sum()
    tot_f_drop = a["fkl"].sum() - b["fkl"].sum()

    def contrib(mask, key_a, key_b, total):
        return float((a[key_a][mask].sum() - b[key_b][mask].sum()) / total)

    rdom = (a["rkl"] >= A) & (a["rkl"] > RATIO * a["fkl"])
    bhigh1 = (a["rkl"] >= A) & (a["fkl"] >= A) & ~fdom & ~rdom

    splits = []
    split_defs = [
        ("initial RKL>0.2", a["rkl"][fdom] > 0.2),
        ("initial RKL<=0.2", a["rkl"][fdom] <= 0.2),
        ("initial FKL>=1", a["fkl"][fdom] >= 1.0),
        ("initial FKL<1", a["fkl"][fdom] < 1.0),
        ("H_S<0.05", a["hs"][fdom] < 0.05),
        ("H_S>=0.05", a["hs"][fdom] >= 0.05),
        ("top1 match", a["top1"][fdom]),
        ("top1 mismatch", ~a["top1"][fdom]),
    ]
    for name, sel in split_defs:
        ii = idx[sel]
        splits.append({
            "name": name,
            "n": int(len(ii)),
            "rkl1_mean": float(a["rkl"][ii].mean()),
            "rkl500_mean": float(b["rkl"][ii].mean()),
            "fkl1_mean": float(a["fkl"][ii].mean()),
            "fkl500_mean": float(b["fkl"][ii].mean()),
            "rkl_sum_drop": float(1 - b["rkl"][ii].sum() / a["rkl"][ii].sum()),
            "fkl_sum_drop": float(1 - b["fkl"][ii].sum() / a["fkl"][ii].sum()),
        })

    feats = ["rkl", "fkl", "hs", "ht", "ps1", "pt1", "ps_at_t1",
             "pt_at_s1", "covT", "covS", "overlap", "nS5", "nT5"]
    corr = {k: spearman(a[k][fdom], rr) for k in feats}
    corr["top1match"] = spearman(a["top1"][fdom].astype(float), rr)

    result = {
        "n_fkl_dom": int(n),
        "pct_fkl_dom": float(n / len(a["rkl"])),
        "global_rkl_drop": float(1 - b["rkl"].sum() / a["rkl"].sum()),
        "global_fkl_drop": float(1 - b["fkl"].sum() / a["fkl"].sum()),
        "fkl_dom_rkl_drop": float(1 - b["rkl"][fdom].sum() / a["rkl"][fdom].sum()),
        "fkl_dom_fkl_drop": float(1 - b["fkl"][fdom].sum() / a["fkl"][fdom].sum()),
        "fkl_dom_rkl_contribution": contrib(fdom, "rkl", "rkl", tot_r_drop),
        "fkl_dom_fkl_contribution": contrib(fdom, "fkl", "fkl", tot_f_drop),
        "rkl_dom_rkl_contribution": contrib(rdom, "rkl", "rkl", tot_r_drop),
        "rkl_dom_fkl_contribution": contrib(rdom, "fkl", "fkl", tot_f_drop),
        "both_high_rkl_contribution": contrib(bhigh1, "rkl", "rkl", tot_r_drop),
        "both_high_fkl_contribution": contrib(bhigh1, "fkl", "fkl", tot_f_drop),
        "rel_rkl_drop_quantiles": [float(x) for x in np.quantile(rr, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])],
        "rel_fkl_drop_quantiles": [float(x) for x in np.quantile(rf, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])],
        "frac_rkl_drop_ge_50": float((rr >= 0.5).mean()),
        "frac_rkl_drop_ge_80": float((rr >= 0.8).mean()),
        "frac_rkl_increase": float((rr < 0).mean()),
        "frac_fkl_drop_ge_50": float((rf >= 0.5).mean()),
        "frac_fkl_drop_ge_80": float((rf >= 0.8).mean()),
        "frac_fkl_increase": float((rf < 0).mean()),
        "final_still_fkl_dom": int(fnow[fdom].sum()),
        "final_became_both_high": int(bhigh[fdom].sum()),
        "final_became_rkl_dom": int(rnow[fdom].sum()),
        "final_other_or_low": int((fdom & ~(fnow | bhigh | rnow)).sum()),
        "final_rkl_lt_0.1": float((b["rkl"][fdom] < 0.1).mean()),
        "final_rkl_lt_0.05": float((b["rkl"][fdom] < 0.05).mean()),
        "final_fkl_lt_0.5": float((b["fkl"][fdom] < 0.5).mean()),
        "trajectory": traj,
        "splits": splits,
        "feature_spearman_with_rel_rkl_drop": corr,
        "step500_means": {
            "rkl": float(b["rkl"].mean()),
            "fkl": float(b["fkl"].mean()),
        },
        "step1_means": {
            "rkl": float(a["rkl"].mean()),
            "fkl": float(a["fkl"].mean()),
        },
    }

    with open(f"{OUT}/fkl_dom_rkl_repair.json", "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    L = []
    L.append("# FKL-dom 区域：RKL 能修复吗？\n")
    L.append(f"Reference：`outputs/long_run_20261112/rkl` full-RKL 500 步。"
             f"FKL-dom 在 step1 定义：FKL≥{A} 且 FKL>{RATIO:g}·RKL，共 {n:,} 个位置（{n/len(a['rkl'])*100:.2f}%）。\n")
    L.append("## 结论\n")
    L.append("- **只能部分修复，而且主要不是通过 RKL 方向修复的。**")
    L.append(f"- FKL-dom 的 RKL 总量降 **{result['fkl_dom_rkl_drop']*100:.1f}%**（均值 {a['rkl'][fdom].mean():.3f}→{b['rkl'][fdom].mean():.3f}），"
             f"远低于全局 RKL 降幅 {result['global_rkl_drop']*100:.1f}%、RKL-dom 的 80.9% 和 both-high 的 42.7%。")
    L.append(f"- 同期 FKL 总量降 **{result['fkl_dom_fkl_drop']*100:.1f}%**（均值 {a['fkl'][fdom].mean():.3f}→{b['fkl'][fdom].mean():.3f}）。"
             f"也就是说，RKL 训练让这个区域在 FKL 方向上改善更多，RKL 本身几乎没怎么动。")
    L.append(f"- FKL-dom 只贡献了总 RKL 降幅的 **{result['fkl_dom_rkl_contribution']*100:.1f}%**，"
             f"却贡献了总 FKL 降幅的 **{result['fkl_dom_fkl_contribution']*100:.1f}%**。"
             "RKL 损失的总量主要被 both-high（65.1% RKL 降幅）和 RKL-dom（33.0%）拿走。")
    L.append(f"- step500 时仍有 **{result['final_still_fkl_dom']:,}/{n:,} = {result['final_still_fkl_dom']/n*100:.1f}%** 留在 FKL-dom；"
             f"{result['final_became_both_high']:,} 个变成 both-high，{result['final_became_rkl_dom']:,} 个变成 RKL-dom。\n")

    L.append("## 逐位置修复分布\n")
    L.append("| 指标 | q0 | q10 | q25 | q50 | q75 | q90 | q100 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, arr in [("相对 RKL 降幅", rr), ("相对 FKL 降幅", rf)]:
        qs = np.quantile(arr, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        L.append(f"| {name} | " + " | ".join(f"{x*100:.1f}%" for x in qs) + " |")
    L.append(f"\nRKL 降幅 ≥50% 的位置只有 **{result['frac_rkl_drop_ge_50']*100:.1f}%**（≥80% 只有 {result['frac_rkl_drop_ge_80']*100:.1f}%），"
             f"**{result['frac_rkl_increase']*100:.1f}% 的位置 RKL 反而上升**。"
             f"FKL 降幅 ≥50% 的有 {result['frac_fkl_drop_ge_50']*100:.1f}%，但仍有 {result['frac_fkl_increase']*100:.1f}% 上升。\n")

    L.append("## 500 步轨迹（step1 FKL-dom 固定）\n")
    L.append("| step | RKL 均值 | FKL 均值 | H_S | covT | 仍是 FKL-dom | RKL 份额 | FKL 份额 |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in traj:
        L.append(f"| {t['step']} | {t['rkl_mean']:.3f} | {t['fkl_mean']:.3f} | {t['hs_mean']:.3f} | "
                 f"{t['covT_mean']:.3f} | {t['n_still_fkl_dom']:,} | {t['rkl_share']*100:.1f}% | {t['fkl_share']*100:.1f}% |")
    L.append("\n读法：RKL 在前 80 步几乎不动（0.481→0.473），FKL 已经降了 8%；"
             "到 step500 RKL 才降 15%，FKL 降 40.5%。H_S 从 0.120 升到 0.206，covT 从 0.724 升到 0.757——"
             "学生主要在“变宽、补教师的尾部”，不是在把 RKL 压到教师 top1 上。\n")

    L.append("## 哪些子集能修？\n")
    L.append("| 子集 | n | RKL 均值 step1→500 | RKL 总量降幅 | FKL 均值 step1→500 | FKL 总量降幅 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s in splits:
        L.append(f"| {s['name']} | {s['n']:,} | {s['rkl1_mean']:.3f}→{s['rkl500_mean']:.3f} | "
                 f"{s['rkl_sum_drop']*100:.1f}% | {s['fkl1_mean']:.3f}→{s['fkl500_mean']:.3f} | {s['fkl_sum_drop']*100:.1f}% |")
    L.append("\n关键分界是 **initial RKL**：")
    L.append("- initial RKL>0.2 的 2,134 个位置：RKL −16.5%，FKL −42.2%；")
    L.append("- initial RKL≤0.2 的 2,351 个位置：RKL **+2.9%（变差）**，FKL −25.1%。")
    L.append("- 同理，initial FKL<1 的一半 RKL +3.1%；H_S<0.05 的更尖子集 RKL −18.0%（比 H_S≥0.05 的 −10.7% 好），"
             "top1 mismatch 子集 RKL −19.1%（比 top1 match 的 −7.9% 好）。")
    L.append("- 结论：RKL 只能修 FKL-dom 里 **RKL 本来就不小** 的那一小半；RKL 很小的一半基本是 no-op，"
             "甚至会因为其他位置的参数更新而轻微变差。\n")

    L.append("## 预测修复幅度的特征（FKL-dom 内，Spearman）\n")
    L.append("| 特征 | 与相对 RKL 降幅的相关 |")
    L.append("|---|---:|")
    for k in sorted(corr, key=lambda x: -abs(corr[x]))[:8]:
        L.append(f"| {k} | {corr[k]:+.3f} |")
    L.append("\n相关性都很弱（|ρ|≤0.16）：没有单一的初始特征能强预测修复。相对而言，"
             "初始 RKL 越高（+0.161）、教师 top1 越低（pt1/pt_at_s1 −0.12）、"
             "初始 covT/overlap 越低（−0.15）的位置，RKL 降幅略大——都是“本来离教师更远、可降空间更大”的位置。\n")

    L.append("## 为什么 RKL 修不动 FKL-dom\n")
    L.append("- FKL-dom 在 step1 只占总 RKL 的 **6.9%**；full-RKL 的损失被 both-high（72.5%）和 RKL-dom（19.4%）主导，"
             "FKL-dom 分到的梯度份额很小。")
    L.append("- FKL-dom 的 RKL 本身很小（均值 0.481，中位 0.178），单看 RKL 梯度也小；"
             "而它的 FKL 很大（均值 2.514），说明问题在“教师有学生没有的尾部质量”，不是“学生在教师不认可的 token 上有多余质量”。"
             "RKL 的目标是让学生覆盖教师，但 RKL 权重只按 pS 计；对这些近 one-hot 的学生，RKL 对“补教师尾部”的推动很弱。")
    L.append("- 实测 H_S 从 0.120→0.206、covT 0.724→0.757，说明参数共享确实让学生变宽、补了一些教师尾部，所以 FKL 降了 40.5%；"
             "但 RKL 只降 15%，因为补尾部的同时，学生 top1 附近的质量也可能被重新分配，RKL 收益被抵消。")
    L.append("- 所以 **想修 FKL-dom，RKL 不是合适的目标函数**；应该用 FKL（或 FKL 加权的混合），"
             "并且要针对 FKL 大、RKL 小的位置给足权重。\n")

    L.append("## 可选后续实验\n")
    L.append("- **FKL-dom 动态 mask + FKL loss**：每步选 `FKL≥a 且 FKL>r·RKL` 的位置，只在这些位置做 FKL，200 步后评测。"
             "这是直接检验“修 FKL-dom 是否能转成能力”的臂。")
    L.append("- **FKL-dom 动态 mask + RKL loss**：同样位置只做 RKL，作为“给足权重后 RKL 能不能修”的对照。"
             "如果这个臂 RKL 仍降不动，说明问题不在权重而在目标函数。")
    L.append("- 现有 allpos dynamic FKL（50.76/69.72）说明全位置 FKL 并不自动带来最好 benchmark；"
             "FKL-dom 只占 5.2% 位置，单独修它可能更接近一个窄臂，收益不确定，但方向上是目前缺的对照。")

    with open(f"{OUT}/FKL_DOM_RKL_REPAIR_zh.md", "w") as fh:
        fh.write("\n".join(L))

    print("\n".join(L))
    print(f"\nSaved: {OUT}/fkl_dom_rkl_repair.json, {OUT}/FKL_DOM_RKL_REPAIR_zh.md")


if __name__ == "__main__":
    main()
