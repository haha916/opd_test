"""Short-step position-selection experiment: fine-grained report (2026-12-07).

Reads outputs/shortstep_*_20261207/eval/per_arm/*.npz and writes
  analysis/REPORT_zh.md
  analysis/summary.json
  analysis/detail_overall.csv     (domain x arm x step x channel)
  analysis/detail_strata.csv      (the same, stratified)

Domains
  pool_trained      positions actually trained (--flag)
  pool_other        same 64 training trajectories, untrained positions
  heldout_student   student-generated held-out trajectories (repl64)
  heldout_teacher   teacher-generated benchmark trajectories (aime24/25,amc23)

Channels: Δrkl, Δfkl (Δ = base − arm; positive = closer to teacher).

Strata
  pool_trained/pool_other : design quadrant (hs>1/ht>1 & rkl1>0.2), top1match
  heldout_student         : teacher-entropy bins, top1match, student-top1 bins
  heldout_teacher         : benchmark, teacher-entropy bins
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC_POS = REPO / "tasks/mass_select_20261205/positions.npz"
POOL_FEAT = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"

HT_EDGES = [0.0, 0.2, 0.5, 0.8, 1.0, 1.5, 3.0, np.inf]
PS1_EDGES = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]


def load(f):
    with np.load(f) as d:
        return {k: d[k] for k in d.files}


def arm_keys(d):
    rk = [k for k in d if k.startswith("rkl_") and k != "rkl_base"]
    fk = [k for k in d if k.startswith("fkl_") and k != "fkl_base"]
    if len(rk) != 1 or len(fk) != 1:
        raise KeyError(f"cannot resolve arm keys in {list(d)}")
    return rk[0], fk[0]


def deltas(d):
    rk, fk = arm_keys(d)
    return (d["rkl_base"].astype(float) - d[rk].astype(float),
            d["fkl_base"].astype(float) - d[fk].astype(float))


def stats(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None
    pos, neg = x[x > 0], x[x < 0]
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.quantile(x, 0.10)),
        "p90": float(np.quantile(x, 0.90)),
        "better_frac": float((x > 0).mean()),
        "worse_frac": float((x < 0).mean()),
        "mean_better": float(pos.mean()) if len(pos) else float("nan"),
        "mean_worse": float(neg.mean()) if len(neg) else float("nan"),
    }


def bin_label_list(edges):
    out = []
    for i in range(len(edges) - 1):
        out.append(f"{edges[i]:g}-{edges[i+1]:g}"
                   if np.isfinite(edges[i + 1]) else f">={edges[i]:g}")
    return out


def bin_idx(v, edges):
    """Integer bin codes (int8); -1 = outside the edges."""
    idx = np.full(len(v), -1, dtype=np.int8)
    for i in range(len(edges) - 1):
        idx[(v >= edges[i]) & (v < edges[i + 1])] = i
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",
                    default=str(REPO / "outputs/shortstep_conflict_20261207"))
    ap.add_argument("--flag", default="mass_hi_760")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    arms = ["rkl", "fkl"]
    steps = [1, 2, 5]

    pz = np.load(SRC_POS)
    trained = {(int(t), int(p)) for t, p, f in
               zip(pz["traj"], pz["pos"], pz[args.flag].astype(bool)) if f}
    # pool join: quadrant / top1match features
    pf = np.load(POOL_FEAT)
    pf_traj, pf_pos = pf["traj"], pf["pos"]
    pf_hs, pf_ht, pf_tm = pf["hs_base"], pf["ht_base"], pf["top1match_base"]
    pool_feat = {}
    for i, (t, p) in enumerate(zip(pf_traj, pf_pos)):
        pool_feat[(int(t), int(p))] = {
            "hs": float(pf_hs[i]), "ht": float(pf_ht[i]),
            "top1match": bool(pf_tm[i])}
    pz_traj, pz_pos = pz["traj"], pz["pos"]
    pz_hs, pz_ht, pz_r1 = pz["hs"], pz["ht"], pz["rkl1"]
    pz_feat = {}
    for i, (t, p) in enumerate(zip(pz_traj, pz_pos)):
        pz_feat[(int(t), int(p))] = {
            "hs": float(pz_hs[i]), "ht": float(pz_ht[i]),
            "rkl1": float(pz_r1[i])}
    QUAD_NAMES = ["HH", "HL", "LH", "LL", "floor<0.2"]
    pool_quad, pool_top1 = {}, {}
    for k, f in pz_feat.items():
        if f["rkl1"] > 0.2:
            if f["hs"] > 1 and f["ht"] > 1:
                q = 0
            elif f["hs"] > 1:
                q = 1
            elif f["ht"] > 1:
                q = 2
            else:
                q = 3
        else:
            q = 4
        pool_quad[k] = q
        pool_top1[k] = bool(pool_feat.get(k, {}).get("top1match", False))

    overall, strata = [], []
    md = [f"# 短步数选位实验 极细报告  flag={args.flag}", "",
          "Δ = base − arm(正 = 更接近老师;负 = 该通道变差)。"
          "好/差 = Δ>0 / Δ<0 的位置比例;好均/差均 = 对应侧的条件均值。", ""]

    def put(store, arm, s, domain, channel, stat, stype="ALL", sv="ALL"):
        rec = {"arm": arm, "step": s, "domain": domain, "channel": channel,
               "stratum_type": stype, "stratum": sv, **stat}
        store.append(rec)

    md += ["## 四域总体", "",
           "| arm | step | 域 | 通道 | n | 均值 | 中位 | P10 | P90 | 变好% | 变差% | 好均 | 差均 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for s in steps:
            print(f"[overall] {arm} s{s}", flush=True)
            jobs = []
            fp = root / f"eval/per_arm/pool_{arm}_s{s:03d}.npz"
            if fp.exists():
                d = load(fp)
                km = {(int(t), int(p)): i for i, (t, p) in
                      enumerate(zip(d["traj"], d["pos"]))}
                keys = list(km)
                idx_t = np.array([km[k] for k in keys if k in trained])
                idx_o = np.array([km[k] for k in keys if k not in trained])
                jobs.append(("pool_trained", d, idx_t, None))
                jobs.append(("pool_other", d, idx_o, None))
            fh = root / f"eval/per_arm/holdout_pos_{arm}_s{s:03d}.npz"
            if fh.exists():
                jobs.append(("heldout_student", load(fh), None, None))
            ft = root / f"eval/per_arm/teacher_pos_{arm}_s{s:03d}.npz"
            if ft.exists():
                jobs.append(("heldout_teacher", load(ft), None, None))
            for domain, d, idx, _ in jobs:
                dr, df = deltas(d)
                if idx is not None:
                    dr, df = dr[idx], df[idx]
                for ch, x in (("rkl", dr), ("fkl", df)):
                    st = stats(x)
                    put(overall, arm, s, domain, ch, st)
                    md.append(f"| {arm} | {s} | {domain} | {ch} | {st['n']} | "
                              f"{st['mean']:+.4f} | {st['median']:+.4f} | "
                              f"{st['p10']:+.4f} | {st['p90']:+.4f} | "
                              f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                              f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
    md.append("")

    # ---------- stratified tables -------------------------------------------
    for domain in ("pool_trained", "pool_other", "heldout_student",
                   "heldout_teacher"):
        print(f"[strata] {domain}", flush=True)
        rows_md = [f"### {domain}", "",
                   "| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            for s in steps:
                if domain.startswith("pool"):
                    fp = root / f"eval/per_arm/pool_{arm}_s{s:03d}.npz"
                    if not fp.exists():
                        continue
                    d = load(fp)
                    km = {(int(t), int(p)): i for i, (t, p) in
                          enumerate(zip(d["traj"], d["pos"]))}
                    dr, df = deltas(d)
                    if domain == "pool_trained":
                        sel = [k for k in km if k in trained]
                    else:
                        sel = [k for k in km if k not in trained]
                    idx = np.array([km[k] for k in sel])
                    dr, df = dr[idx], df[idx]
                    quad = np.array([pool_quad[k] for k in sel], dtype=np.int8)
                    tm = np.array([pool_top1[k] for k in sel])
                    for qi, sv in enumerate(QUAD_NAMES):
                        m = (quad == qi)
                        if not m.any():
                            continue
                        for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                            st = stats(x)
                            put(strata, arm, s, domain, ch, st, "quadrant", sv)
                            rows_md.append(
                                f"| {arm} | {s} | {domain} | {ch} | quad={sv} | "
                                f"{st['n']} | {st['mean']:+.4f} | "
                                f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
                    for sv in (True, False):
                        m = (tm == sv)
                        if not m.any():
                            continue
                        for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                            st = stats(x)
                            put(strata, arm, s, domain, ch, st, "top1match",
                                str(sv))
                            rows_md.append(
                                f"| {arm} | {s} | {domain} | {ch} | top1match={sv} | "
                                f"{st['n']} | {st['mean']:+.4f} | "
                                f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
                elif domain == "heldout_student":
                    fh = root / f"eval/per_arm/holdout_pos_{arm}_s{s:03d}.npz"
                    if not fh.exists():
                        continue
                    d = load(fh)
                    dr, df = deltas(d)
                    ht = d["ht_base"].astype(float)
                    ps1 = d["ps1_base"].astype(float)
                    tm = d["top1match_base"].astype(bool)
                    for stype, vals, edges in (
                            ("teacher_entropy", ht, HT_EDGES),
                            ("student_top1", ps1, PS1_EDGES)):
                        codes = bin_idx(vals, edges)
                        for bi, sv in enumerate(bin_label_list(edges)):
                            m = (codes == bi)
                            if not m.any():
                                continue
                            for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                                st = stats(x)
                                put(strata, arm, s, domain, ch, st, stype, sv)
                                rows_md.append(
                                    f"| {arm} | {s} | {domain} | {ch} | {stype}={sv} | "
                                    f"{st['n']} | {st['mean']:+.4f} | "
                                    f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                    f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
                    for sv in (True, False):
                        m = (tm == sv)
                        for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                            st = stats(x)
                            put(strata, arm, s, domain, ch, st, "top1match",
                                str(sv))
                            rows_md.append(
                                f"| {arm} | {s} | {domain} | {ch} | top1match={sv} | "
                                f"{st['n']} | {st['mean']:+.4f} | "
                                f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
                else:  # heldout_teacher
                    ft = root / f"eval/per_arm/teacher_pos_{arm}_s{s:03d}.npz"
                    if not ft.exists():
                        continue
                    d = load(ft)
                    dr, df = deltas(d)
                    ht = d["ht_base"].astype(float)
                    for bi, bname in enumerate(d["benches"]):
                        m = (d["bench_id"] == bi)
                        sv = str(bname)
                        if not m.any():
                            continue
                        for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                            st = stats(x)
                            put(strata, arm, s, domain, ch, st, "bench", sv)
                            rows_md.append(
                                f"| {arm} | {s} | {domain} | {ch} | bench={sv} | "
                                f"{st['n']} | {st['mean']:+.4f} | "
                                f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
                    codes = bin_idx(ht, HT_EDGES)
                    for bi, sv in enumerate(bin_label_list(HT_EDGES)):
                        m = (codes == bi)
                        if not m.any():
                            continue
                        for ch, x in (("rkl", dr[m]), ("fkl", df[m])):
                            st = stats(x)
                            put(strata, arm, s, domain, ch, st,
                                "teacher_entropy", sv)
                            rows_md.append(
                                f"| {arm} | {s} | {domain} | {ch} | ht={sv} | "
                                f"{st['n']} | {st['mean']:+.4f} | "
                                f"{st['better_frac']:.1%} | {st['worse_frac']:.1%} | "
                                f"{st['mean_better']:+.4f} | {st['mean_worse']:+.4f} |")
        rows_md.append("")
        md += rows_md

    (out / "REPORT_zh.md").write_text("\n".join(md))

    fields = ["arm", "step", "domain", "channel", "n", "mean", "median",
              "p10", "p90", "better_frac", "worse_frac", "mean_better",
              "mean_worse"]
    with open(out / "detail_overall.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in overall:
            w.writerow({k: r.get(k) for k in fields})
    sfields = ["arm", "step", "domain", "channel", "stratum_type", "stratum",
               "n", "mean", "median", "p10", "p90", "better_frac",
               "worse_frac", "mean_better", "mean_worse"]
    with open(out / "detail_strata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sfields)
        w.writeheader()
        for r in strata:
            w.writerow({k: r.get(k) for k in sfields})
    (out / "summary.json").write_text(json.dumps(
        {"flag": args.flag, "overall": overall, "strata": strata}, indent=2))
    print(f"wrote {out/'REPORT_zh.md'} ({len(overall)} overall, "
          f"{len(strata)} strata rows)")


if __name__ == "__main__":
    main()
