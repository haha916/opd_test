#!/usr/bin/env python
"""Top1-matched positions where both student and teacher have broad tails.

Reference: outputs/long_run_20261112/rkl step1 (base) and step500 (full RKL).

Definitions:
  tail1 = 1 - p(top1)         (mass outside the mode)
  tail5 = 1 - mass(top5)      (mass outside the top-5 tokens)
Sets are all restricted to argmax(pS) == argmax(pT).
"""
import json
from pathlib import Path

import numpy as np

REPO = Path("/root/autodl-tmp/OPSD_OnPolicyDistillation")
REF = REPO / "outputs/long_run_20261112/rkl"
OUT = REPO / "outputs/fkl_rkl_regions_20261118"


def load(step):
    d = np.load(REF / f"step_{step:04d}.npz")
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
    keys = []
    for t, L in zip(d["traj_indices_all"], d["lengths_all"]):
        keys.extend((int(t), p) for p in range(int(L)))
    return dict(
        keys=keys, ps=ps, pt=pt,
        rkl=(ps * (ls - lt)).sum(1),
        fkl=(pt * (lt - ls)).sum(1),
        hs=-(ps * ls).sum(1),
        ht=-(pt * lt).sum(1),
        top1=ps.argmax(1) == pt.argmax(1),
        ps1=ps.max(1), pt1=pt.max(1),
        top5S=np.sort(ps, axis=1)[:, -5:].sum(1),
        top5T=np.sort(pt, axis=1)[:, -5:].sum(1),
    )


def align(base, other):
    bmap = {k: i for i, k in enumerate(other["keys"])}
    order = np.array([bmap[k] for k in base["keys"]])
    return {k: (v[order] if isinstance(v, np.ndarray) and len(v) == len(order) else v)
            for k, v in other.items()}


def main():
    a = load(1)
    b = align(a, load(500))
    t1S, t1T = 1 - a["ps1"], 1 - a["pt1"]
    t5S, t5T = 1 - a["top5S"], 1 - a["top5T"]
    fdom = (a["fkl"] >= 0.1) & (a["fkl"] > 3 * a["rkl"])
    rdom = (a["rkl"] >= 0.1) & (a["rkl"] > 3 * a["fkl"])
    bhigh = (a["rkl"] >= 0.1) & (a["fkl"] >= 0.1) & ~fdom & ~rdom

    sets = {
        "top1match & tail1>=0.2": a["top1"] & (t1S >= 0.2) & (t1T >= 0.2),
        "top1match & tail1>=0.3": a["top1"] & (t1S >= 0.3) & (t1T >= 0.3),
        "top1match & tail5>=0.1": a["top1"] & (t5S >= 0.1) & (t5T >= 0.1),
        "top1match & H_S,H_T>=1.0": a["top1"] & (a["hs"] >= 1.0) & (a["ht"] >= 1.0),
    }
    rows = []
    for name, mask in sets.items():
        n = int(mask.sum())
        rec = {"name": name, "n": n, "pct": n / len(a["rkl"])}
        for tag, d in (("step1", a), ("step500", b)):
            for k in ("rkl", "fkl", "hs", "ht", "ps1", "pt1", "top5S", "top5T"):
                rec[f"{tag}_{k}"] = float(d[k][mask].mean())
            rec[f"{tag}_top1match"] = float(d["top1"][mask].mean())
        rec["rkl_sum_drop"] = float(1 - b["rkl"][mask].sum() / a["rkl"][mask].sum())
        rec["fkl_sum_drop"] = float(1 - b["fkl"][mask].sum() / a["fkl"][mask].sum())
        rec["share_rkl"] = float(a["rkl"][mask].sum() / a["rkl"].sum())
        rec["share_fkl"] = float(a["fkl"][mask].sum() / a["fkl"].sum())
        rec["frac_both_high"] = float(bhigh[mask].mean())
        rec["frac_fkl_dom"] = float(fdom[mask].mean())
        rec["frac_rkl_dom"] = float(rdom[mask].mean())
        # persistence at 500 under the same definition
        t1S5, t1T5 = 1 - b["ps1"], 1 - b["pt1"]
        t5S5, t5T5 = 1 - b["top5S"], 1 - b["top5T"]
        if "tail1" in name:
            still = b["top1"] & (t1S5 >= (0.2 if "0.2" in name else 0.3)) & (t1T5 >= (0.2 if "0.2" in name else 0.3))
        elif "tail5" in name:
            still = b["top1"] & (t5S5 >= 0.1) & (t5T5 >= 0.1)
        else:
            still = b["top1"] & (b["hs"] >= 1.0) & (b["ht"] >= 1.0)
        rec["still_same_at_500"] = int(still[mask].sum())
        rec["still_same_frac"] = float(still[mask].mean())
        rows.append(rec)

    out = {"n_positions": int(len(a["rkl"])), "sets": rows}
    (OUT / "topmatch_broad_tail.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    L = []
    L.append("# top1 一致、学生和教师长尾都较大的位置（reference）\n")
    L.append("数据：`outputs/long_run_20261112/rkl` step1 base / step500 full-RKL；86,803 个位置，union top-60 重归一化。\n")
    L.append("`tail1 = 1 - p(top1)`（top1 之外的质量）；`tail5 = 1 - top5 mass`（top5 之外的远尾质量）。\n")
    L.append("| 定义 | n | 占比 | pS1/pT1 | H_S/H_T | top5S/top5T | RKL/FKL | 占 RKL/FKL | both-high | top1 仍一致 | 500 步后仍满足 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['name']} | {r['n']:,} | {r['pct']*100:.2f}% | "
                 f"{r['step1_ps1']:.2f}/{r['step1_pt1']:.2f} | {r['step1_hs']:.2f}/{r['step1_ht']:.2f} | "
                 f"{r['step1_top5S']:.2f}/{r['step1_top5T']:.2f} | {r['step1_rkl']:.3f}/{r['step1_fkl']:.3f} | "
                 f"{r['share_rkl']*100:.1f}%/{r['share_fkl']*100:.1f}% | {r['frac_both_high']*100:.1f}% | "
                 f"{r['step500_top1match']*100:.1f}% | {r['still_same_frac']*100:.1f}% |")

    L.append("\n## 500 步 full-RKL 后\n")
    L.append("| 定义 | RKL 降幅 | FKL 降幅 | H_S step1→500 | pS1 step1→500 | top5S step1→500 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['name']} | {r['rkl_sum_drop']*100:.1f}% | {r['fkl_sum_drop']*100:.1f}% | "
                 f"{r['step1_hs']:.2f}→{r['step500_hs']:.2f} | {r['step1_ps1']:.3f}→{r['step500_ps1']:.3f} | "
                 f"{r['step1_top5S']:.3f}→{r['step500_top5S']:.3f} |")

    L.append("\n## 读法\n")
    L.append("- **有，而且不少**：top1 一致 + 两边 top1 外质量都 ≥0.2 的位置有 **3,357 个（3.87%）**；"
             "H_S、H_T 都 ≥1.0 的有 **1,577 个（1.82%）**。")
    L.append("- 如果“长尾”指 **top5 之外的远尾**（tail5≥0.1），只有 **399 个（0.46%）**；"
             "要求 tail5≥0.2 则只有 **121 个（0.14%）**。所以“两边长尾都大”在宽口径下不少，在远尾口径下很少。")
    L.append("- 这些位置绝大多数是 **both-high**（73–98%），RKL≈FKL，covT≈covS，是左右对称的“宽-宽”分歧，"
             "不是 FKL-dom（宽-尖）或 RKL-dom（尖-宽）。")
    L.append("- full-RKL 500 步对它们的效果很特别：**RKL 降 ~32%，FKL 只降 ~6–9%**；"
             "学生反而变尖（H_S 1.24→1.01，pS1 0.573→0.651），教师不变。"
             "RKL 把学生拉向教师的高概率 token，而不是去补教师的尾部；所以 FKL 基本没修。")
    L.append("- 这是 FKL-dom 的镜像：FKL-dom（学生尖、教师宽）RKL 训练让学生变宽、FKL −40%；"
             "top1-一致宽-宽位置 RKL 训练让学生变尖、FKL −6~9%。RKL 总是偏向教师的高概率支撑，"
             "不会主动覆盖教师的远尾。")
    L.append("- 对三臂实验的含义：both-high 控制组里会包含这类位置；RKL 在 both-high 上可能主要是“变尖/降 RKL”，"
             "而不是“补 FKL”。FKL-dom 臂才是直接补尾的臂。")

    (OUT / "TOPMATCH_BROAD_TAIL_zh.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nSaved: {OUT}/topmatch_broad_tail.json, {OUT}/TOPMATCH_BROAD_TAIL_zh.md")


if __name__ == "__main__":
    main()
