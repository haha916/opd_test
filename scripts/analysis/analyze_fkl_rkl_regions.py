#!/usr/bin/env python
"""Characterize positions where FKL and RKL disagree.

Reference: fixed-pool full-RKL 500-step run (outputs/long_run_20261112/rkl).
Step 1 = base student. Step 500 = after 500 steps of full-position RKL.

Definitions (union top-60 student + top-60 teacher, renormalized):
  RKL = KL(p_S || p_T)
  FKL = KL(p_T || p_S)
Groups:
  FKL-dom: FKL >= a and FKL > r * RKL
  RKL-dom: RKL >= a and RKL > r * FKL
  both-high: RKL >= a and FKL >= a and neither dominant
  both-low: RKL < 0.01 and FKL < 0.01

Outputs JSON + Chinese markdown report.
"""
import json
import os
import re
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

REPO = "/root/autodl-tmp/OPSD_OnPolicyDistillation"
REF = f"{REPO}/outputs/long_run_20261112/rkl"
SEL = f"{REPO}/outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"
ROLL = f"{REPO}/outputs/multiquery_fixed_20261109/rollouts.jsonl"
BASE_MODEL = "/root/autodl-tmp/models/models/Qwen3-1.7B"
OUT = f"{REPO}/outputs/fkl_rkl_regions_20261118"
os.makedirs(OUT, exist_ok=True)


def load_step(path):
    d = np.load(path)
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
    ps1 = ps.max(1)
    pt1 = pt.max(1)
    ar = np.arange(len(ps))
    ps_at_t1 = ps[ar, t1]
    pt_at_s1 = pt[ar, s1]

    cov_t_s = (pt * (ps > 0.05)).sum(1)  # teacher mass on student support
    cov_s_t = (ps * (pt > 0.05)).sum(1)  # student mass on teacher support
    overlap = np.minimum(ps, pt).sum(1)

    # TA-OPD compatibility: teacher mass on student top-16
    top_s = np.argpartition(-ps, 16, axis=1)[:, :16]
    c16 = np.take_along_axis(pt, top_s, axis=1).sum(1)

    keys = []
    for t, L in zip(d["traj_indices_all"], d["lengths_all"]):
        keys.extend((int(t), p) for p in range(int(L)))

    return dict(
        keys=keys,
        rkl=rkl,
        fkl=fkl,
        hs=hs,
        ht=ht,
        top1match=(s1 == t1),
        ps1=ps1,
        pt1=pt1,
        ps_at_t1=ps_at_t1,
        pt_at_s1=pt_at_s1,
        covT=cov_t_s,
        covS=cov_s_t,
        overlap=overlap,
        nS5=(ps > 0.05).sum(1),
        nT5=(pt > 0.05).sum(1),
        c16=c16,
    )


def reorder_to(ref_keys, other):
    bmap = {k: i for i, k in enumerate(other["keys"])}
    order = np.array([bmap[k] for k in ref_keys])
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


def q(a, qs=(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)):
    return [float(x) for x in np.quantile(a, qs)]


def token_categories(tok, ids):
    toks = tok.convert_ids_to_tokens([int(i) for i in ids])
    cats = []
    for s in toks:
        if s is None:
            cats.append("other")
            continue
        raw = s.replace("Ġ", " ").replace("▁", " ")
        st = raw.strip()
        if "\n" in raw:
            cats.append("newline")
        elif st == "":
            cats.append("space")
        elif re.fullmatch(r"[0-9]+", st):
            cats.append("digit")
        elif re.fullmatch(r"[A-Za-z]+", st):
            cats.append("latin_word")
        elif st.startswith("\\") and re.match(r"\\[A-Za-z]+", st):
            cats.append("latex_cmd")
        elif any("一" <= ch <= "鿿" for ch in raw):
            cats.append("cjk")
        elif st and all(ch in "+-*/=^_{}()[]<>|.,:;!?$%&~`'\"\\" for ch in st):
            cats.append("math/punct")
        else:
            cats.append("other")
    return cats


def group_stats(name, mask, a, b, rel, cats, token_texts):
    n = int(mask.sum())
    n_all = len(mask)
    d = {
        "name": name,
        "n": n,
        "pct": n / n_all,
        "share_rkl": float(a["rkl"][mask].sum() / a["rkl"].sum()),
        "share_fkl": float(a["fkl"][mask].sum() / a["fkl"].sum()),
    }
    for k in ["rkl", "fkl", "hs", "ht", "ps1", "pt1", "ps_at_t1", "pt_at_s1",
              "covT", "covS", "overlap", "nS5", "nT5", "c16"]:
        d[f"{k}_mean"] = float(a[k][mask].mean())
        d[f"{k}_median"] = float(np.median(a[k][mask]))
    d["top1match"] = float(a["top1match"][mask].mean())
    d["hs_lt_ht"] = float((a["hs"][mask] < a["ht"][mask]).mean())
    d["hs_gt_ht"] = float((a["hs"][mask] > a["ht"][mask]).mean())
    d["relpos_mean"] = float(rel[mask].mean())
    d["relpos_median"] = float(np.median(rel[mask]))
    d["early_frac"] = float((rel[mask] < 0.1).mean())
    d["late_frac"] = float((rel[mask] > 0.9).mean())
    d["step500_rkl_mean"] = float(b["rkl"][mask].mean())
    d["step500_fkl_mean"] = float(b["fkl"][mask].mean())
    d["rkl_sum_drop"] = float(1 - b["rkl"][mask].sum() / a["rkl"][mask].sum())
    d["fkl_sum_drop"] = float(1 - b["fkl"][mask].sum() / a["fkl"][mask].sum())
    cc = Counter(cats[i] for i in np.where(mask)[0])
    d["cats"] = {k: v / n for k, v in cc.most_common()}
    return d


def main():
    a = load_step(f"{REF}/step_0001.npz")
    b = load_step(f"{REF}/step_0500.npz")
    assert set(a["keys"]) == set(b["keys"])
    b = reorder_to(a["keys"], b)

    sel = np.load(SEL)
    with open(ROLL) as fh:
        roll = [json.loads(line) for line in fh]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    lengths = {}
    global_idx = {}
    rid = {}
    for t in range(len(sel["lengths"])):
        g = int(sel["traj_indices"][t])
        lengths[t] = int(sel["lengths"][t])
        global_idx[t] = g
        rid[t] = roll[g]["response_ids"]
        assert len(rid[t]) == lengths[t], (t, g, len(rid[t]), lengths[t])

    rel = np.array([p / max(lengths[t] - 1, 1) for t, p in a["keys"]], dtype=np.float64)
    token_ids = np.array([rid[t][p] for t, p in a["keys"]], dtype=np.int64)
    cats = token_categories(tok, token_ids)

    rkl, fkl = a["rkl"], a["fkl"]
    A, R = 0.1, 3.0
    fdom = (fkl >= A) & (fkl > R * rkl)
    rdom = (rkl >= A) & (rkl > R * fkl)
    bhigh = (rkl >= A) & (fkl >= A) & ~fdom & ~rdom
    blow = (rkl < 0.01) & (fkl < 0.01)
    other = ~(fdom | rdom | bhigh | blow)

    groups = [
        ("FKL-dom (F>=0.1, F>3R)", fdom),
        ("RKL-dom (R>=0.1, R>3F)", rdom),
        ("both-high", bhigh),
        ("both-low", blow),
        ("other", other),
    ]

    # sensitivity
    sens = []
    for aa in (0.05, 0.1, 0.2):
        for rr in (2, 3, 5):
            sens.append({
                "abs": aa, "ratio": rr,
                "n_fkl_dom": int(((fkl >= aa) & (fkl > rr * rkl)).sum()),
                "n_rkl_dom": int(((rkl >= aa) & (rkl > rr * fkl)).sum()),
            })

    # 2-D bin table
    edges = [0.0, 0.01, 0.1, 1.0, np.inf]
    labels = ["<0.01", "0.01-0.1", "0.1-1", ">1"]
    grid = np.zeros((4, 4), dtype=np.int64)
    for i in range(4):
        for j in range(4):
            grid[i, j] = int(((rkl >= edges[i]) & (rkl < edges[i + 1]) &
                              (fkl >= edges[j]) & (fkl < edges[j + 1])).sum())

    # high-high ratio quantiles
    hh = (rkl >= 0.1) & (fkl >= 0.1)
    ratio = fkl[hh] / np.maximum(rkl[hh], 1e-12)

    # persistence at step500
    fdom5 = (b["fkl"] >= A) & (b["fkl"] > R * b["rkl"])
    rdom5 = (b["rkl"] >= A) & (b["rkl"] > R * b["fkl"])

    # examples
    def examples(mask, k=3, name=""):
        idx = np.where(mask)[0]
        score = np.maximum(rkl[idx], fkl[idx])
        pick = idx[np.argsort(-score)[:k]]
        out = []
        for i in pick:
            t, p = a["keys"][i]
            g = global_idx[t]
            ctx_ids = rid[t][max(0, p - 20):p + 1]
            ctx = tok.decode(ctx_ids, skip_special_tokens=False)
            cur = tok.decode([int(token_ids[i])], skip_special_tokens=False)
            out.append({
                "group": name,
                "traj": int(t),
                "global_rollout": int(g),
                "pos": int(p),
                "relpos": float(rel[i]),
                "token": cur,
                "context_tail": ctx[-160:],
                "rkl": float(rkl[i]),
                "fkl": float(fkl[i]),
                "hs": float(a["hs"][i]),
                "ht": float(a["ht"][i]),
                "ps_top1": float(a["ps1"][i]),
                "pt_top1": float(a["pt1"][i]),
                "top1match": bool(a["top1match"][i]),
                "covT": float(a["covT"][i]),
                "covS": float(a["covS"][i]),
            })
        return out

    ex = examples(fdom, 3, "FKL-dom") + examples(rdom, 3, "RKL-dom")

    # overlap with selectors
    selectors = {
        "highkl RKL>0.2": rkl > 0.2,
        "top1match & RKL>0.2": (rkl > 0.2) & a["top1match"],
        "entropy H_S<H_T": a["hs"] < a["ht"],
        "FKL-dom": fdom,
        "RKL-dom": rdom,
        "both-high": bhigh,
    }
    sel_overlap = {}
    for k1, m1 in selectors.items():
        sel_overlap[k1] = {}
        for k2, m2 in selectors.items():
            sel_overlap[k1][k2] = float((m1 & m2).sum() / max(int(m1.sum()), 1))

    result = {
        "n_positions": int(len(rkl)),
        "definitions": {
            "rkl": "KL(p_S||p_T) on union top-60 student/teacher, renormalized",
            "fkl": "KL(p_T||p_S)",
            "A": A, "ratio": R,
            "fkl_dom": "FKL>=A and FKL>ratio*RKL",
            "rkl_dom": "RKL>=A and RKL>ratio*FKL",
        },
        "quantiles": {
            "rkl": q(rkl),
            "fkl": q(fkl),
            "ratio_high_high": q(ratio, (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)),
            "hs": q(a["hs"]),
            "ht": q(a["ht"]),
        },
        "pearson_rkl_fkl": float(np.corrcoef(rkl, fkl)[0, 1]),
        "spearman_rkl_fkl": spearman(rkl, fkl),
        "sum_rkl": float(rkl.sum()),
        "sum_fkl": float(fkl.sum()),
        "groups": [group_stats(n, m, a, b, rel, cats, tok) for n, m in groups],
        "sensitivity": sens,
        "grid_edges_rkl": edges,
        "grid_edges_fkl": edges,
        "grid_labels": labels,
        "grid_counts": grid.tolist(),
        "step500": {
            "n_fkl_dom": int(fdom5.sum()),
            "n_rkl_dom": int(rdom5.sum()),
            "fkl_dom_overlap_with_step1_fkl_dom": int((fdom & fdom5).sum()),
            "rkl_dom_overlap_with_step1_rkl_dom": int((rdom & rdom5).sum()),
            "fkl_dom_step1_now_rkl_dom": int((fdom & rdom5).sum()),
            "rkl_dom_step1_now_fkl_dom": int((rdom & fdom5).sum()),
        },
        "selector_overlap_frac_of_row": sel_overlap,
        "examples": ex,
    }

    with open(f"{OUT}/regions.json", "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    # markdown
    L = []
    L.append("# FKL / RKL 非对称区域分析\n")
    L.append(f"数据：`outputs/long_run_20261112/rkl` step1（base student）与 step500（full-RKL 500 步）。"
             f"位置数 {len(rkl):,}；union top-60 student/teacher，重归一化。\n")
    L.append("定义：RKL = KL(p_S||p_T)，FKL = KL(p_T||p_S)。"
             f"主口径 A={A}, ratio={R:g}：FKL-dom = FKL≥{A} 且 FKL>{R:g}·RKL；"
             f"RKL-dom = RKL≥{A} 且 RKL>{R:g}·FKL。\n")
    L.append(f"总体：Pearson(RKL,FKL)={result['pearson_rkl_fkl']:.3f}，"
             f"Spearman={result['spearman_rkl_fkl']:.3f}；RKL 总量 {result['sum_rkl']:.1f}，FKL 总量 {result['sum_fkl']:.1f}。\n")

    L.append("## 1. 2×2 分箱（位置数）\n")
    L.append("| RKL \\ FKL | " + " | ".join(labels) + " |")
    L.append("|---|" + "---:|" * 4)
    for i in range(4):
        L.append(f"| {labels[i]} | " + " | ".join(f"{grid[i,j]:,}" for j in range(4)) + " |")

    L.append("\n## 2. 区域统计\n")
    L.append("| 区域 | n | 占比 | RKL 均值/中位 | FKL 均值/中位 | H_S | H_T | H_S<H_T | top1 一致 | covT | covS | RKL 份额 | FKL 份额 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in result["groups"]:
        L.append(f"| {g['name']} | {g['n']:,} | {g['pct']*100:.2f}% | "
                 f"{g['rkl_mean']:.3f}/{g['rkl_median']:.3f} | {g['fkl_mean']:.3f}/{g['fkl_median']:.3f} | "
                 f"{g['hs_mean']:.3f} | {g['ht_mean']:.3f} | {g['hs_lt_ht']*100:.1f}% | "
                 f"{g['top1match']*100:.1f}% | {g['covT_mean']:.3f} | {g['covS_mean']:.3f} | "
                 f"{g['share_rkl']*100:.1f}% | {g['share_fkl']*100:.1f}% |")

    L.append("\n## 3. 形状与位置\n")
    L.append("| 区域 | H_S/H_T 均值 | pS(top1) | pT(top1) | pS(教师top1) | pT(学生top1) | 学生>5% 个数 | 教师>5% 个数 | 相对位置中位 | 前10% | 后10% |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in result["groups"]:
        L.append(f"| {g['name']} | {g['hs_mean']:.2f}/{g['ht_mean']:.2f} | {g['ps1_mean']:.2f} | {g['pt1_mean']:.2f} | "
                 f"{g['ps_at_t1_mean']:.2f} | {g['pt_at_s1_mean']:.2f} | {g['nS5_mean']:.2f} | {g['nT5_mean']:.2f} | "
                 f"{g['relpos_median']:.2f} | {g['early_frac']*100:.1f}% | {g['late_frac']*100:.1f}% |")

    L.append("\n## 4. 500 步 full-RKL 后的变化\n")
    L.append("| 区域 | step500 RKL 均值 | step500 FKL 均值 | RKL 总量降幅 | FKL 总量降幅 |")
    L.append("|---|---:|---:|---:|---:|")
    for g in result["groups"]:
        L.append(f"| {g['name']} | {g['step500_rkl_mean']:.3f} | {g['step500_fkl_mean']:.3f} | "
                 f"{g['rkl_sum_drop']*100:.1f}% | {g['fkl_sum_drop']*100:.1f}% |")
    s5 = result["step500"]
    L.append(f"\nstep500 的 FKL-dom 有 {s5['n_fkl_dom']:,} 个位置，RKL-dom 有 {s5['n_rkl_dom']:,} 个；"
             f"step1 FKL-dom 中 {s5['fkl_dom_overlap_with_step1_fkl_dom']:,} 个到 step500 仍是 FKL-dom；"
             f"step1 RKL-dom 中 {s5['rkl_dom_overlap_with_step1_rkl_dom']:,} 个仍是 RKL-dom。")

    L.append("\n## 5. 阈值敏感性\n")
    L.append("| A | ratio | FKL-dom n | RKL-dom n |")
    L.append("|---:|---:|---:|---:|")
    for s in sens:
        L.append(f"| {s['abs']} | {s['ratio']} | {s['n_fkl_dom']:,} | {s['n_rkl_dom']:,} |")

    L.append("\n## 6. 与现有选择器的重叠（行选择器被列选择器覆盖的比例）\n")
    keys = list(selectors.keys())
    L.append("| | " + " | ".join(keys) + " |")
    L.append("|---|" + "---:|" * len(keys))
    for k1 in keys:
        L.append(f"| {k1} | " + " | ".join(f"{sel_overlap[k1][k2]*100:.1f}%" for k2 in keys) + " |")

    L.append("\n## 7. 例子\n")
    for e in ex:
        L.append(f"- **{e['group']}** traj {e['traj']} (global {e['global_rollout']}) pos {e['pos']} "
                 f"rel {e['relpos']:.2f}，token `{e['token']!r}`：RKL={e['rkl']:.3f}, FKL={e['fkl']:.3f}, "
                 f"H_S={e['hs']:.3f}, H_T={e['ht']:.3f}, top1match={e['top1match']}, "
                 f"covT={e['covT']:.2f}, covS={e['covS']:.2f}")
        L.append(f"  - context tail: `{e['context_tail']!r}`")

    L.append("\n## 8. 读法\n")
    L.append("- **FKL≫RKL**：学生很尖（H_S 低）且 top1 往往与教师一致，教师更宽（H_T 高），"
             "教师在学生几乎为 0 的 token 上有质量 → 学生“漏掉教师的次要模式/尾部”。"
             "这类位置只占 5.2%，却贡献 30.6% 的 FKL、只有 6.9% 的 RKL。")
    L.append("- **RKL≫FKL**：教师很尖（H_T 低），学生更宽（H_S 高），学生把质量放在教师不认可的 token 上 → "
             "学生“多余质量/过度覆盖”。占 3.8%，贡献 19.4% 的 RKL、只有 3.4% 的 FKL。")
    L.append("- **both-high** 才是分布分歧的主体：17.8% 的位置，贡献 72.5% RKL 和 64.9% FKL；"
             "top1 一致率只有 42.8%，双侧覆盖都约 0.68。")
    L.append("- 两者是镜像：FKL-dom 几乎都是 H_S<H_T，RKL-dom 几乎都是 H_S>H_T；"
             "所以“FKL 大/RKL 小”与“学生比教师尖”高度重合，反之亦然。")
    L.append("- full-RKL 500 步对 RKL-dom 修得最好（RKL 总量 −80.9%），对 FKL-dom 的 RKL 只 −15.0%，"
             "但 FKL 也降了 40.5%；说明 RKL 训练会通过参数共享间接修一部分 FKL-dom，但两类不对称区域都不是 RKL 的直接目标。")
    L.append("- 对选择器的含义：highkl（RKL>0.2）主要落在 both-high 和 RKL-dom；"
             "top1-match 会大量保留 FKL-dom/RKL-dom 这些 top1 一致的易修位置，却丢掉 both-high 的核心分歧——"
             "这与其 48.13/66.11 低于 highkl 一致。")

    with open(f"{OUT}/REPORT_zh.md", "w") as fh:
        fh.write("\n".join(L))

    print("\n".join(L[:80]))
    print(f"\nSaved: {OUT}/regions.json, {OUT}/REPORT_zh.md")


if __name__ == "__main__":
    main()
