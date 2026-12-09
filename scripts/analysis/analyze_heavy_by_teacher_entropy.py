#!/usr/bin/env python
"""重位（conflict mass>0.5）与 teacher 熵的关系分析.

数据源：
- 全量冲突探针逐位置表 outputs/logit_conflict_full_20261205/<spec>/positions.csv
  （去重优先级 p2_*_all > p0_lh > p1_*，与 analyze_logit_conflict_per_token.py 一致）
- 任务池熵/象限 tasks/mass_select_20261205/positions.npz（hs, ht, rkl1, orig_*）

输出：
- stdout 摘要（大白话判读用）
- outputs/logit_conflict_full_20261205/heavy_entropy/*.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = "outputs/logit_conflict_full_20261205"
TASK_NPZ = "tasks/mass_select_20261205/positions.npz"
OUT = os.path.join(ROOT, "heavy_entropy")
SPEC_ORDER = ["p2_ll_all", "p2_hh_all", "p2_hl", "p0_lh", "p1_ll", "p1_hh"]
HEAVY_T = 0.5
ENT_T = 0.8


def load_probe():
    frames = []
    for s in SPEC_ORDER:
        f = os.path.join(ROOT, s, "positions.csv")
        if os.path.exists(f):
            df = pd.read_csv(f)
            df["spec"] = s
            frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    allp["prio"] = allp["spec"].map({s: i for i, s in enumerate(SPEC_ORDER)})
    allp = allp.sort_values("prio").drop_duplicates(
        subset=["traj", "pos"], keep="first")
    return allp.drop(columns=["prio"])


def main():
    os.makedirs(OUT, exist_ok=True)
    probe = load_probe()
    t = np.load(TASK_NPZ, allow_pickle=True)
    pool = pd.DataFrame({"traj": t["traj"], "pos": t["pos"],
                         "hs": t["hs"], "ht": t["ht"], "rkl1": t["rkl1"]})
    for q in ["orig_HH", "orig_HL", "orig_LH", "orig_LL"]:
        pool[q] = t[q].astype(bool)
    pool["quad"] = np.select(
        [pool.orig_HH, pool.orig_HL, pool.orig_LH, pool.orig_LL],
        ["HH", "HL", "LH", "LL"], default="other")

    m = probe.merge(pool[["traj", "pos", "hs", "ht", "rkl1", "quad"]],
                    on=["traj", "pos"], how="left")
    assert m["hs"].notna().all(), "join 失败：存在未覆盖位置"
    m["heavy"] = (m["conflict_mass_ps"] > HEAVY_T).astype(int)
    m["hi_ht"] = (m["ht"] > ENT_T).astype(int)
    m.to_csv(os.path.join(OUT, "positions_joined.csv"), index=False)

    # ---- 1) teacher 熵 >0.8 vs <=0.8 的重位率 ----
    g = m.groupby("hi_ht")["heavy"].agg(["mean", "sum", "count"])
    g.index = ["ht<=%.1f" % ENT_T, "ht>%.1f" % ENT_T]
    print("== 重位率（mass>%.1f）按 teacher 熵 ==" % HEAVY_T)
    print(g.round(4).to_string())
    g.round(4).to_csv(os.path.join(OUT, "heavy_rate_by_hiteq.csv"))

    # ---- 2) ht 分箱 x 象限的重位率 ----
    bins = [0, 0.2, 0.5, 0.8, 1.5, 3.0, np.inf]
    labels = ["<0.2", "0.2-0.5", "0.5-0.8", "0.8-1.5", "1.5-3", ">3"]
    m["ht_bin"] = pd.cut(m["ht"], bins=bins, labels=labels)
    piv = m.pivot_table(index="ht_bin", columns="quad",
                        values="heavy", aggfunc="mean", observed=True)
    cnt = m.pivot_table(index="ht_bin", columns="quad",
                        values="heavy", aggfunc="count", observed=True)
    print("\n== 重位率：teacher 熵分箱 x 象限（格内 n）==")
    for c in piv.columns:
        piv[c] = piv[c].round(3).astype(str) + " (" + cnt[c].fillna(0).astype(int).astype(str) + ")"
    print(piv.to_string())
    piv.to_csv(os.path.join(OUT, "heavy_rate_htbin_quad.csv"))

    # ---- 3) ht>0.8 内部：重位的构成 ----
    hi = m[m.hi_ht == 1]
    comp = hi.groupby("quad").agg(
        n=("heavy", "count"), heavy_rate=("heavy", "mean"),
        median_mass=("conflict_mass_ps", "median")).round(4)
    print("\n== ht>0.8 内部：按象限 ==")
    print(comp.to_string())
    comp.to_csv(os.path.join(OUT, "heavy_hi_ht_by_quad.csv"))
    comp2 = hi.groupby("top1match").agg(
        n=("heavy", "count"), heavy_rate=("heavy", "mean"),
        median_mass=("conflict_mass_ps", "median")).round(4)
    print("\n== ht>0.8 内部：按 top1 一致 ==")
    print(comp2.to_string())
    comp2.to_csv(os.path.join(OUT, "heavy_hi_ht_by_match.csv"))

    # ---- 4) 重位与什么相关：Spearman（mass 连续 + heavy 0/1）----
    cols = ["ht", "hs", "hs_ht_gap", "rkl", "fkl", "rkl1"]
    m["hs_ht_gap"] = m["hs"] - m["ht"]
    rows = []
    for c in cols:
        sp_m = m[["conflict_mass_ps", c]].corr(method="spearman").iloc[0, 1]
        sp_h = m[["heavy", c]].corr(method="spearman").iloc[0, 1]
        rows.append({"var": c, "spearman_mass": round(sp_m, 3),
                     "spearman_heavy": round(sp_h, 3)})
    corr = pd.DataFrame(rows)
    print("\n== 单变量相关（全 18,963 位）==")
    print(corr.to_string(index=False))
    corr.to_csv(os.path.join(OUT, "spearman.csv"), index=False)

    # ---- 5) 重位 vs 非重位画像 ----
    prof = m.groupby("heavy")[["ht", "hs", "rkl", "fkl", "rkl1"]].median().round(3)
    prof["match_rate"] = m.groupby("heavy")["top1match"].mean().round(3)
    prof["n"] = m.groupby("heavy").size()
    print("\n== 重位(1) vs 非重位(0) 画像（中位数）==")
    print(prof.to_string())
    prof.to_csv(os.path.join(OUT, "heavy_profile.csv"))
    print("\n产物目录:", OUT)


if __name__ == "__main__":
    main()
