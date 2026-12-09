"""dyn_mixed experiments report (2026-12-08).

Two full-pool arms (every step recomputes a dynamic loss split):
  dynmixed      heavy (conflict mass > threshold) -> FKL, rest -> RKL
  dynmixed_rev  heavy -> RKL, rest -> FKL  (reversed control)

Reads outputs/dynmixed_20261208/eval/per_arm/* and writes
  analysis/REPORT_zh.md, detail_strata.csv, compare_arms.csv, summary.json

Domains: pool (all 86,803 = all trained), heldout_student (repl64),
heldout_teacher (teacher trajectories).  Δ = base − arm; positive = closer to
teacher.  Comparison d = Δ_rev − Δ_normal (positive = reversed arm better).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC_POS = REPO / "tasks/mass_select_20261205/positions.npz"
POOL_FEAT = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"
ALLPOS_JSON = REPO / "outputs/allpos_rkl_T1p1_20261119/eval/holdout_kl.json"

HT_EDGES = [0.0, 0.2, 0.5, 0.8, 1.0, 1.5, 3.0, np.inf]
PS1_EDGES = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
QUAD = ["HH", "HL", "LH", "LL", "floor<0.2"]


def bin_label_list(edges):
    return [f"{edges[i]:g}-{edges[i+1]:g}" if np.isfinite(edges[i + 1])
            else f">={edges[i]:g}" for i in range(len(edges) - 1)]


def bin_idx(v, edges):
    idx = np.full(len(v), -1, dtype=np.int8)
    for i in range(len(edges) - 1):
        idx[(v >= edges[i]) & (v < edges[i + 1])] = i
    return idx


def load(f):
    with np.load(f) as d:
        return {k: d[k] for k in d.files}


def deltas(d, arm):
    return (d["rkl_base"].astype(float) - d[f"rkl_{arm}"].astype(float),
            d["fkl_base"].astype(float) - d[f"fkl_{arm}"].astype(float))


def stats(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None
    pos, neg = x[x > 0], x[x < 0]
    return {"n": int(len(x)), "mean": float(x.mean()),
            "median": float(np.median(x)),
            "p10": float(np.quantile(x, 0.10)),
            "p90": float(np.quantile(x, 0.90)),
            "better_frac": float((x > 0).mean()),
            "worse_frac": float((x < 0).mean()),
            "mean_better": float(pos.mean()) if len(pos) else float("nan"),
            "mean_worse": float(neg.mean()) if len(neg) else float("nan")}


def pair_by_key(dh, dl, ka="traj", kb="pos"):
    kh = {(int(a), int(b)): i for i, (a, b)
          in enumerate(zip(dh[ka], dh[kb]))}
    kl = {(int(a), int(b)): i for i, (a, b)
          in enumerate(zip(dl[ka], dl[kb]))}
    keys = [k for k in kh if k in kl]
    return keys, np.array([kh[k] for k in keys]), \
        np.array([kl[k] for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "outputs/dynmixed_20261208"))
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    PER = root / "eval/per_arm"

    arms = []
    for a in ("dynmixed", "dynmixed_rev"):
        if (PER / f"pool_{a}.npz").exists():
            arms.append(a)
    L = ["# dyn_mixed 全池动态 FKL/RKL 实验(200 步,正向 + 反向对照)", "",
         "每步用训练前向的闭式判据重算：token 冲突 ⟺ "
         "0 < log(ps/pt) < RKL − margin；位置 mass = 冲突 token 的 ps 之和；"
         "mass>0.5 → 重位。正向：重位→FKL、其余→RKL；反向：重位→RKL、其余→FKL。",
         "Δ = base − arm(正 = 更接近老师)。", ""]

    # ---- aggregate JSON summaries ------------------------------------------
    L += ["## 汇总(JSON)", "",
          "| set | arm | metric | base | arm | reduction |", "|---|---|---|---|---|---|"]
    for tag, f in (("heldout", "holdout_{}.json"),
                   ("teacher", "teacher_eval_{}.json")):
        for a in arms:
            p = PER / f.format(a)
            if not p.exists():
                continue
            d = json.load(open(p))
            b = d["models"]["base"]
            am = d["models"].get(a, {})
            for m in ("rkl", "fkl", "jsd"):
                if m not in am:
                    continue
                L.append(f"| {tag} | {a} | {m} | {b.get(m):.5f} | "
                         f"{am.get(m):.5f} | "
                         f"{am.get(m + '_reduction', float('nan')):.1%} |")
    if ALLPOS_JSON.exists():
        d = json.load(open(ALLPOS_JSON))
        a = d["models"].get("arm", {})
        L += ["", "参考(allpos_rkl 200 步,同一 heldout): "
              f"RKL 降 {a.get('rkl_reduction', float('nan')):.1%} / "
              f"FKL 降 {a.get('fkl_reduction', float('nan')):.1%} / "
              f"JSD 降 {a.get('jsd_reduction', float('nan')):.1%}"]
    L.append("")

    # ---- feature maps -------------------------------------------------------
    pz = np.load(SRC_POS)
    pz_hs, pz_ht, pz_r1 = pz["hs"], pz["ht"], pz["rkl1"]
    quad, ptm = {}, {}
    for i, (t, p) in enumerate(zip(pz["traj"], pz["pos"])):
        k = (int(t), int(p))
        hs, ht, r1 = float(pz_hs[i]), float(pz_ht[i]), float(pz_r1[i])
        if r1 > 0.2:
            q = 0 if (hs > 1 and ht > 1) else 1 if hs > 1 else \
                2 if ht > 1 else 3
        else:
            q = 4
        quad[k] = q
    pf = np.load(POOL_FEAT)
    for i, (t, p) in enumerate(zip(pf["traj"], pf["pos"])):
        ptm[(int(t), int(p))] = bool(pf["top1match_base"][i])

    rows = []

    def put(arm, domain, ch, stype, sv, st):
        rows.append({"arm": arm, "domain": domain, "channel": ch,
                     "stratum_type": stype, "stratum": sv, **st})

    # ---- per-arm domain + strata -------------------------------------------
    data = {}
    for a in arms:
        d = {}
        for name, f in (("pool", f"pool_{a}.npz"),
                        ("heldout_student", f"holdout_pos_{a}.npz"),
                        ("heldout_teacher", f"teacher_pos_{a}.npz")):
            p = PER / f
            if p.exists():
                d[name] = load(p)
        data[a] = d

    for a in arms:
        L += [f"# arm = {a}", "", "## 三域总体", "",
              "| 域 | 通道 | n | 均值 | 中位 | P10 | P90 | 变好% | 变差% | 好均 | 差均 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in ("pool", "heldout_student", "heldout_teacher"):
            d = data[a].get(name)
            if d is None:
                continue
            dr, df = deltas(d, a)
            for ch, x in (("rkl", dr), ("fkl", df)):
                st = stats(x)
                put(a, name, ch, "ALL", "ALL", st)
                L.append(f"| {name} | {ch} | {st['n']} | {st['mean']:+.4f} | "
                         f"{st['median']:+.4f} | {st['p10']:+.4f} | "
                         f"{st['p90']:+.4f} | {st['better_frac']:.1%} | "
                         f"{st['worse_frac']:.1%} | {st['mean_better']:+.4f} | "
                         f"{st['mean_worse']:+.4f} |")
        L.append("")

        def strata_table(domain, d, groups, dr, df):
            L2 = [f"### {domain}", "",
                  "| 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |",
                  "|---|---|---|---|---|---|---|---|"]
            for stype, sv, m in groups:
                if not m.any():
                    continue
                for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                    st = stats(x)
                    put(a, domain, ch, stype, sv, st)
                    L2.append(f"| {ch} | {stype}={sv} | {st['n']} | "
                              f"{st['mean']:+.4f} | {st['better_frac']:.1%} | "
                              f"{st['worse_frac']:.1%} | "
                              f"{st['mean_better']:+.4f} | "
                              f"{st['mean_worse']:+.4f} |")
            L2.append("")
            return L2

        d = data[a].get("pool")
        if d is not None:
            km = {(int(t), int(p)): i for i, (t, p)
                  in enumerate(zip(d["traj"], d["pos"]))}
            keys = list(km)
            q = np.array([quad[k] for k in keys], dtype=np.int8)
            tm = np.array([ptm.get(k, False) for k in keys])
            dr, df = deltas(d, a)
            groups = [("quad", QUAD[i], q == i) for i in range(5)]
            groups += [("top1match", str(v), tm == v) for v in (True, False)]
            L += strata_table("pool", d, groups, dr, df)
        d = data[a].get("heldout_student")
        if d is not None:
            dr, df = deltas(d, a)
            ht = d["ht_base"].astype(float)
            ps1 = d["ps1_base"].astype(float)
            tm = d["top1match_base"].astype(bool)
            groups = []
            for name, v, edges in (("ht", ht, HT_EDGES),
                                   ("ps1", ps1, PS1_EDGES)):
                codes = bin_idx(v, edges)
                groups += [(name, sv, codes == i)
                           for i, sv in enumerate(bin_label_list(edges))]
            groups += [("top1match", str(v), tm == v) for v in (True, False)]
            L += strata_table("heldout_student", d, groups, dr, df)
        d = data[a].get("heldout_teacher")
        if d is not None:
            dr, df = deltas(d, a)
            ht = d["ht_base"].astype(float)
            bid = d["bench_id"]
            groups = [("bench", str(d["benches"][b]), bid == b)
                      for b in range(len(d["benches"]))]
            codes = bin_idx(ht, HT_EDGES)
            groups += [("ht", sv, codes == i)
                       for i, sv in enumerate(bin_label_list(HT_EDGES))]
            L += strata_table("heldout_teacher", d, groups, dr, df)

    # ---- reversed vs normal comparison -------------------------------------
    comp = []
    if "dynmixed" in data and "dynmixed_rev" in data:
        L += ["# 反向对照 vs 正向(d = Δ_rev − Δ_normal,正 = 反向更好)", "",
              "| 域 | 通道 | d (mean±SE) | rev 均 | rev 好/差 | norm 均 | norm 好/差 | n |",
              "|---|---|---|---|---|---|---|---|"]
        for name in ("pool", "heldout_student", "heldout_teacher"):
            dn = data["dynmixed"].get(name)
            drv = data["dynmixed_rev"].get(name)
            if dn is None or drv is None:
                continue
            ka = "row" if name == "heldout_teacher" else "traj"
            _, in_, ir = pair_by_key(dn, drv, ka, "pos")
            drn, dfn = deltas(dn, "dynmixed")
            drr, dfr = deltas(drv, "dynmixed_rev")
            for ch, an, ar in (("rkl", drn[in_], drr[ir]),
                               ("fkl", dfn[in_], dfr[ir])):
                d = ar - an
                mu = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                L.append(f"| {name} | {ch} | {mu:+.5f}±{se:.5f} | "
                         f"{ar.mean():+.5f} | {(ar > 0).mean():.1%}/"
                         f"{(ar < 0).mean():.1%} | {an.mean():+.5f} | "
                         f"{(an > 0).mean():.1%}/{(an < 0).mean():.1%} | "
                         f"{len(d)} |")
                comp.append({"domain": name, "channel": ch, "d": mu,
                             "se": se, "rev_mean": float(ar.mean()),
                             "rev_better": float((ar > 0).mean()),
                             "rev_worse": float((ar < 0).mean()),
                             "norm_mean": float(an.mean()),
                             "norm_better": float((an > 0).mean()),
                             "norm_worse": float((an < 0).mean()),
                             "n": int(len(d))})
        L.append("")

    (out / "REPORT_zh.md").write_text("\n".join(L))
    fields = ["arm", "domain", "channel", "stratum_type", "stratum", "n",
              "mean", "median", "p10", "p90", "better_frac", "worse_frac",
              "mean_better", "mean_worse"]
    with open(out / "detail_strata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(out / "compare_arms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["domain", "channel", "d", "se",
                                           "rev_mean", "rev_better",
                                           "rev_worse", "norm_mean",
                                           "norm_better", "norm_worse", "n"])
        w.writeheader()
        for r in comp:
            w.writerow(r)
    (out / "summary.json").write_text(json.dumps(
        {"rows": rows, "compare": comp}, indent=2))
    print(f"wrote {out/'REPORT_zh.md'} ({len(rows)} rows, {len(comp)} compare)")


if __name__ == "__main__":
    main()
