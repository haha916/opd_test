#!/usr/bin/env python
"""Why does LH-FKL's non-target conclusion flip between trajectory sets?

Existing per-position evals only:
  - teacher trajectories: outputs/bal_quad_20261128/eval/teacher_position_kl.npz
  - held-out trajectories: eval/holdout_position_kl.npz
  - training trajectories: eval/pool_position_kl.npz

Outputs:
  outputs/bal_quad_20261128/analysis_lh_fkl/REPORT_zh.md
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_scatter_drkl_dfkl.png
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_positive_tail.png
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_joint_bars.png
  outputs/bal_quad_20261128/analysis_lh_fkl/fig_covariate_dist.png
"""
from __future__ import annotations

from pathlib import Path
import glob
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/bal_quad_20261128"
OUTDIR = ROOT / "analysis_lh_fkl"
OUTDIR.mkdir(parents=True, exist_ok=True)

ARM = "lh_fkl"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _common(z):
    hs = z["hs_base"].astype(np.float64)
    ht = z["ht_base"].astype(np.float64)
    r0 = z["rkl_base"].astype(np.float64)
    f0 = z["fkl_base"].astype(np.float64)
    ra = z[f"rkl_{ARM}"].astype(np.float64)
    fa = z[f"fkl_{ARM}"].astype(np.float64)
    tm = z["top1match_base"].astype(bool)
    ps1 = z["ps1_base"].astype(np.float64)
    pt1 = z["pt1_base"].astype(np.float64)
    return hs, ht, r0, f0, ra, fa, tm, ps1, pt1


def load_teacher():
    z = np.load(ROOT / "eval/teacher_position_kl.npz")
    hs, ht, r0, f0, ra, fa, tm, ps1, pt1 = _common(z)
    target = (hs < 1) & (ht >= 1) & (r0 > 0.2)
    return dict(
        name="teacher", hs=hs, ht=ht, r0=r0, f0=f0, ra=ra, fa=fa,
        tm=tm, ps1=ps1, pt1=pt1, mask=~target,
        ids=z["row"].astype(np.int64), pos=z["pos"].astype(np.int64),
        bench_id=z["bench_id"].astype(np.int64), benches=list(z["benches"]),
    )


def load_holdout():
    z = np.load(ROOT / "eval/holdout_position_kl.npz")
    hs, ht, r0, f0, ra, fa, tm, ps1, pt1 = _common(z)
    target = (hs < 1) & (ht >= 1) & (r0 > 0.2)
    return dict(
        name="heldout", hs=hs, ht=ht, r0=r0, f0=f0, ra=ra, fa=fa,
        tm=tm, ps1=ps1, pt1=pt1, mask=~target,
        ids=z["traj"].astype(np.int64), pos=z["pos"].astype(np.int64),
    )


def load_pool():
    p = np.load(ROOT / "eval/pool_position_kl.npz")
    q = np.load(REPO / "tasks/balanced_quadrants_20261128/positions.npz")
    hs = q["hs"].astype(np.float64)
    ht = q["ht"].astype(np.float64)
    r0 = p["rkl_base"].astype(np.float64)
    f0 = p["fkl_base"].astype(np.float64)
    ra = p[f"rkl_{ARM}"].astype(np.float64)
    fa = p[f"fkl_{ARM}"].astype(np.float64)
    flag = q["bal_fkl_match_LH"].astype(bool)
    # pool top1match is not saved; call it unknown and use a False placeholder.
    return dict(
        name="pool_other", hs=hs, ht=ht, r0=r0, f0=f0, ra=ra, fa=fa,
        tm=np.zeros(len(r0), dtype=bool), ps1=np.ones(len(r0)),
        pt1=np.ones(len(r0)), mask=~flag,
        ids=q["traj"].astype(np.int64), pos=q["pos"].astype(np.int64),
    )


T = load_teacher()
H = load_holdout()
P = load_pool()


# ---------------------------------------------------------------------------
# Basic stats
# ---------------------------------------------------------------------------
def dr_df(d):
    return d["ra"] - d["r0"], d["fa"] - d["f0"]


def joint(d, mask=None):
    m = d["mask"] if mask is None else mask
    dr, df = dr_df(d)
    dr = dr[m]
    df = df[m]
    both = (dr < 0) & (df < 0)
    ronly = (dr < 0) & (df >= 0)
    fonly = (dr >= 0) & (df < 0)
    neither = (dr >= 0) & (df >= 0)
    return dict(n=len(dr), dr=dr, df=df, both=both, ronly=ronly,
                fonly=fonly, neither=neither,
                mean_r=float(dr.mean()), mean_f=float(df.mean()),
                med_r=float(np.median(dr)), med_f=float(np.median(df)),
                frac_both=float(both.mean()), frac_ronly=float(ronly.mean()),
                frac_fonly=float(fonly.mean()), frac_neither=float(neither.mean()))


def tail(x, qs=(0.1, 0.5, 1.0, 5.0, 10.0)):
    """Top-q% tail among ALL positions, ranked by x descending.

    This matches the scatter/tail figure x-axis (fraction of all positions).
    """
    n = len(x)
    order = np.argsort(-x)
    xs = x[order]
    pos = x[x > 0]
    neg = x[x < 0]
    out = dict(n=n, pos_n=len(pos), neg_n=len(neg),
               pos_sum=float(pos.sum()), neg_sum=float(neg.sum()),
               net=float(x.sum()), mean=float(x.mean()),
               pos_share=float(len(pos) / n), neg_share=float(len(neg) / n))
    top = {}
    trim = {}
    for q in qs:
        k = int(np.ceil(q / 100.0 * n))
        k = min(max(k, 1), n)
        top_sum = float(xs[:k][xs[:k] > 0].sum())
        top[q] = dict(n=k, sum=top_sum,
                      share_pos=float(top_sum / pos.sum()),
                      to_mean=float(top_sum / n))
        trim[q] = float(xs[k:].mean())
    out["top"] = top
    out["trim"] = trim
    return out


# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------
def strat_1d(name, xT, xH, dT, dH, nb=5, min_count=100):
    x = np.concatenate([xT, xH])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    cT = np.clip(np.digitize(xT, edges) - 1, 0, len(edges) - 2)
    cH = np.clip(np.digitize(xH, edges) - 1, 0, len(edges) - 2)
    drT, dfT = dT
    drH, dfH = dH
    rows = []
    for s in np.unique(np.concatenate([cT, cH])):
        mT = cT == s
        mH = cH == s
        if mT.sum() < min_count or mH.sum() < min_count:
            continue
        rows.append((s, int(mT.sum()), int(mH.sum()),
                     float(drT[mT].mean()), float(dfT[mT].mean()),
                     float(drH[mH].mean()), float(dfH[mH].mean())))
    if not rows:
        return None
    nT = np.array([r[1] for r in rows], float)
    nH = np.array([r[2] for r in rows], float)
    rT = np.array([r[3] for r in rows])
    fT = np.array([r[4] for r in rows])
    rH = np.array([r[5] for r in rows])
    fH = np.array([r[6] for r in rows])
    wH = nH / nH.sum()
    wP = (nT + nH) / (nT.sum() + nH.sum())
    return dict(name=name, rows=rows, n_strata=len(rows),
                adjT_r=float((wH * rT).sum()), adjT_f=float((wH * fT).sum()),
                adjH_r=float((wH * rH).sum()), adjH_f=float((wH * fH).sum()),
                diff_r=float((wH * (rT - rH)).sum()),
                diff_f=float((wH * (fT - fH)).sum()),
                diff_r_pool=float((wP * (rT - rH)).sum()),
                diff_f_pool=float((wP * (fT - fH)).sum()),
                wH=wH, wP=wP, rT=rT, fT=fT, rH=rH, fH=fH)


def strat_nd(cols_T, cols_H, dT, dH, nb=3, min_count=100):
    # quantile bins per column on pooled data; combine into a stratum code.
    edges = []
    X = np.vstack([np.column_stack(cols_T), np.column_stack(cols_H)])
    for j in range(X.shape[1]):
        edges.append(np.unique(np.quantile(X[:, j], np.linspace(0, 1, nb + 1))))

    def code(cols):
        c = np.zeros(len(cols[0]), dtype=np.int64)
        for j, e in enumerate(edges):
            c = c * len(e) + np.clip(np.digitize(cols[j], e) - 1, 0, len(e) - 2)
        return c

    cT = code(cols_T)
    cH = code(cols_H)
    drT, dfT = dT
    drH, dfH = dH
    rows = []
    for s in np.unique(np.concatenate([cT, cH])):
        mT = cT == s
        mH = cH == s
        if mT.sum() < min_count or mH.sum() < min_count:
            continue
        rows.append((s, int(mT.sum()), int(mH.sum()),
                     float(drT[mT].mean()), float(dfT[mT].mean()),
                     float(drH[mH].mean()), float(dfH[mH].mean())))
    if not rows:
        return None
    nT = np.array([r[1] for r in rows], float)
    nH = np.array([r[2] for r in rows], float)
    rT = np.array([r[3] for r in rows])
    fT = np.array([r[4] for r in rows])
    rH = np.array([r[5] for r in rows])
    fH = np.array([r[6] for r in rows])
    wH = nH / nH.sum()
    wP = (nT + nH) / (nT.sum() + nH.sum())
    return dict(n_strata=len(rows),
                covered_T=int(nT.sum()), covered_H=int(nH.sum()),
                adjT_r=float((wH * rT).sum()), adjT_f=float((wH * fT).sum()),
                adjH_r=float((wH * rH).sum()), adjH_f=float((wH * fH).sum()),
                diff_r=float((wH * (rT - rH)).sum()),
                diff_f=float((wH * (fT - fH)).sum()),
                diff_r_pool=float((wP * (rT - rH)).sum()),
                diff_f_pool=float((wP * (fT - fH)).sum()))


# ---------------------------------------------------------------------------
# Lengths (for relative-position diagnostics)
# ---------------------------------------------------------------------------
def lengths_teacher():
    paths = sorted(Path(p) for p in glob.glob(
        str(REPO / "scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl")))
    out = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            out.append(min(len(r["response_ids"]), 16384))
    return np.asarray(out, dtype=np.int64)


def lengths_selected(name, maxresp=7168):
    all_rows = [json.loads(line) for line in open(
        REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl")]
    sel = json.load(open(
        REPO / "outputs/multiquery_fixed_20261109/state_diversity" / name))
    return np.asarray([min(len(all_rows[i]["response_ids"]), maxresp)
                       for i in sel], dtype=np.int64)


T_LEN = lengths_teacher()
H_LEN = lengths_selected("selected_repl_64.json")
P_LEN = lengths_selected("selected_64.json")


# ---------------------------------------------------------------------------
# Compute everything
# ---------------------------------------------------------------------------
t_dr, t_df = dr_df(T)
h_dr, h_df = dr_df(H)
p_dr, p_df = dr_df(P)

t_hi = T["mask"] & (T["r0"] > 0.2)
h_hi = H["mask"] & (H["r0"] > 0.2)
p_hi = P["mask"] & (P["r0"] > 0.2)

sets = [
    ("teacher non-target", T, T["mask"]),
    ("teacher high-KL", T, t_hi),
    ("heldout non-target", H, H["mask"]),
    ("heldout high-KL", H, h_hi),
    ("pool other", P, P["mask"]),
    ("pool high-KL", P, p_hi),
]
joints = {name: joint(d, m) for name, d, m in sets}

# tail stats for teacher / heldout all non-target
tails = {}
for name, d, m in [("teacher", T, T["mask"]), ("heldout", H, H["mask"]),
                   ("pool", P, P["mask"])]:
    dr, df = dr_df(d)
    tails[name] = {"r": tail(dr[m]), "f": tail(df[m])}

# per-trajectory stats
def traj_stats(d):
    ids = d["ids"]
    m = d["mask"]
    n = int(ids.max()) + 1
    mr = np.array([ (d["ra"] - d["r0"])[(ids == i) & m].mean() for i in range(n) ])
    mf = np.array([ (d["fa"] - d["f0"])[(ids == i) & m].mean() for i in range(n) ])
    return dict(n=n, mr=mr, mf=mf,
                frac_r_neg=float((mr < 0).mean()),
                frac_f_neg=float((mf < 0).mean()),
                frac_both=float(((mr < 0) & (mf < 0)).mean()),
                frac_neither=float(((mr >= 0) & (mf >= 0)).mean()),
                med_r=float(np.median(mr)), med_f=float(np.median(mf)))

trajs = {name: traj_stats(d) for name, d in
         [("teacher", T), ("heldout", H), ("pool", P)]}

# stratification: 1D requested covariates
dT = (t_dr[T["mask"]], t_df[T["mask"]])
dH = (h_dr[H["mask"]], h_df[H["mask"]])
rT = np.log10(T["r0"][T["mask"]] + 1e-6)
rH = np.log10(H["r0"][H["mask"]] + 1e-6)
fT = np.log10(T["f0"][T["mask"]] + 1e-6)
fH = np.log10(H["f0"][H["mask"]] + 1e-6)
gT = (T["ht"] - T["hs"])[T["mask"]]
gH = (H["ht"] - H["hs"])[H["mask"]]

strat1 = {
    "base RKL": strat_1d("base RKL", rT, rH, dT, dH, nb=5),
    "base FKL": strat_1d("base FKL", fT, fH, dT, dH, nb=5),
    "gap H_T-H_S": strat_1d("gap H_T-H_S", gT, gH, dT, dH, nb=5),
}
# additional covariates
strat1["H_S"] = strat_1d("H_S", T["hs"][T["mask"]], H["hs"][H["mask"]], dT, dH, nb=5)
strat1["H_T"] = strat_1d("H_T", T["ht"][T["mask"]], H["ht"][H["mask"]], dT, dH, nb=5)
strat1["ps1"] = strat_1d("ps1", T["ps1"][T["mask"]], H["ps1"][H["mask"]], dT, dH, nb=4)
strat1["pt1"] = strat_1d("pt1", T["pt1"][T["mask"]], H["pt1"][H["mask"]], dT, dH, nb=4)

# 3D requested: base RKL, base FKL, gap
strat3 = {}
for nb in (3, 4, 5):
    strat3[nb] = strat_nd([rT, fT, gT], [rH, fH, gH], dT, dH, nb=nb, min_count=100)

# 3D with confidence covariates
strat3_conf = {}
for nb in (3, 4):
    strat3_conf[nb] = strat_nd(
        [rT, T["ps1"][T["mask"]], T["pt1"][T["mask"]], T["tm"][T["mask"]].astype(float)],
        [rH, H["ps1"][H["mask"]], H["pt1"][H["mask"]], H["tm"][H["mask"]].astype(float)],
        dT, dH, nb=nb, min_count=100)

# top1 match decomposition
def match_decomp(d):
    m = d["mask"]
    dr, df = dr_df(d)
    out = {}
    for val, name in [(True, "match"), (False, "mismatch")]:
        mm = m & (d["tm"] == val)
        out[name] = dict(n=int(mm.sum()), frac=float(mm.sum() / m.sum()),
                         dr=float(dr[mm].mean()), df=float(df[mm].mean()))
    out["net"] = dict(n=int(m.sum()), frac=1.0,
                      dr=float(dr[m].mean()), df=float(df[m].mean()))
    return out

matchT = match_decomp(T)
matchH = match_decomp(H)

# per-benchmark teacher
bench_stats = []
for i, b in enumerate(T["benches"]):
    m = T["mask"] & (T["bench_id"] == i)
    dr, df = dr_df(T)
    bench_stats.append(dict(bench=b, n=int(m.sum()),
                            frac=float(m.sum() / T["mask"].sum()),
                            dr=float(dr[m].mean()), df=float(df[m].mean()),
                            both=float(((dr[m] < 0) & (df[m] < 0)).mean())))

# per-question teacher mean dRKL (4 samples/question)
rows = T["ids"]
nrow = int(rows.max()) + 1
per_row = np.array([(t_dr[(rows == i) & T["mask"]].mean()) for i in range(nrow)])
per_q = per_row.reshape(-1, 4).mean(1)

# relative position deciles
def rel_table(d, lens):
    m = d["mask"]
    L = lens[d["ids"][m]]
    rel = d["pos"][m] / np.maximum(L, 1)
    dr, df = dr_df(d)
    dr = dr[m]
    df = df[m]
    out = []
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        b = (rel >= edges[i]) & ((rel < edges[i + 1]) if i < 9 else (rel <= 1))
        out.append(dict(lo=i * 10, hi=(i + 1) * 10, n=int(b.sum()),
                        frac=float(b.mean()), dr=float(dr[b].mean()),
                        df=float(df[b].mean())))
    return out

relT = rel_table(T, T_LEN)
relH = rel_table(H, H_LEN)

# covariate distribution summary
def cov_summary(x):
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                p10=float(np.percentile(x, 10)), p25=float(np.percentile(x, 25)),
                p75=float(np.percentile(x, 75)), p90=float(np.percentile(x, 90)))

cov_cols = ["H_S", "H_T", "gap", "base RKL", "base FKL"]
cov_T = dict(zip(cov_cols, [
    cov_summary(T["hs"][T["mask"]]), cov_summary(T["ht"][T["mask"]]),
    cov_summary((T["ht"] - T["hs"])[T["mask"]]),
    cov_summary(T["r0"][T["mask"]]), cov_summary(T["f0"][T["mask"]])]))
cov_H = dict(zip(cov_cols, [
    cov_summary(H["hs"][H["mask"]]), cov_summary(H["ht"][H["mask"]]),
    cov_summary((H["ht"] - H["hs"])[H["mask"]]),
    cov_summary(H["r0"][H["mask"]]), cov_summary(H["f0"][H["mask"]])]))


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def bin_table(name, xT, xH, dT, dH, nb=10):
    x = np.concatenate([xT, xH])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    cT = np.clip(np.digitize(xT, edges) - 1, 0, len(edges) - 2)
    cH = np.clip(np.digitize(xH, edges) - 1, 0, len(edges) - 2)
    drT, dfT = dT
    drH, dfH = dH
    rows = []
    for b in range(len(edges) - 1):
        mT = cT == b
        mH = cH == b
        rows.append(dict(
            bin=b, lo=float(edges[b]), hi=float(edges[b + 1]),
            n_teacher=int(mT.sum()), frac_teacher=float(mT.mean()),
            n_heldout=int(mH.sum()), frac_heldout=float(mH.mean()),
            dr_teacher=float(drT[mT].mean()) if mT.any() else float("nan"),
            df_teacher=float(dfT[mT].mean()) if mT.any() else float("nan"),
            dr_heldout=float(drH[mH].mean()) if mH.any() else float("nan"),
            df_heldout=float(dfH[mH].mean()) if mH.any() else float("nan"),
        ))
    return rows


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")


def gap_fixed_table(xT, xH, dT, dH):
    edges = np.array([-1e9, -0.539, -0.217, -0.040, 0.0, 0.030, 0.300, 1e9])
    labels = ["< -0.539", "-0.539..-0.217", "-0.217..-0.040", "-0.040..0",
              "0..0.030", "0.030..0.300", ">0.300"]
    cT = np.clip(np.digitize(xT, edges) - 1, 0, len(edges) - 2)
    cH = np.clip(np.digitize(xH, edges) - 1, 0, len(edges) - 2)
    drT, dfT = dT
    drH, dfH = dH
    rows = []
    for b, lab in enumerate(labels):
        mT = cT == b
        mH = cH == b
        rows.append(dict(
            label=lab, bin=b, lo=float(edges[b]), hi=float(edges[b + 1]),
            n_teacher=int(mT.sum()), frac_teacher=float(mT.mean()),
            n_heldout=int(mH.sum()), frac_heldout=float(mH.mean()),
            dr_teacher=float(drT[mT].mean()) if mT.any() else float("nan"),
            df_teacher=float(dfT[mT].mean()) if mT.any() else float("nan"),
            dr_heldout=float(drH[mH].mean()) if mH.any() else float("nan"),
            df_heldout=float(dfH[mH].mean()) if mH.any() else float("nan"),
        ))
    return rows


rkl_bins = bin_table("base RKL", rT, rH, dT, dH, nb=10)
fkl_bins = bin_table("base FKL", fT, fH, dT, dH, nb=10)
gap_bins = gap_fixed_table(gT, gH, dT, dH)
write_csv(OUTDIR / "strata_base_rkl.csv", rkl_bins)
write_csv(OUTDIR / "strata_base_fkl.csv", fkl_bins)
write_csv(OUTDIR / "strata_gap.csv", gap_bins)

summary_json = {
    "arm": ARM,
    "n": {k: int(v["n"]) for k, v in joints.items()},
    "joint": {k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else None)
                  for kk, vv in v.items() if kk not in ("dr", "df", "both", "ronly", "fonly", "neither")}
              for k, v in joints.items()},
    "tails": tails,
    "trajs": {k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else None)
                  for kk, vv in v.items() if kk not in ("mr", "mf")}
              for k, v in trajs.items()},
    "strat1": {k: (None if v is None else {kk: vv for kk, vv in v.items()
                                            if kk in ("n_strata", "adjT_r", "adjT_f",
                                                      "adjH_r", "adjH_f", "diff_r", "diff_f")})
               for k, v in strat1.items()},
    "strat3": {str(k): v for k, v in strat3.items()},
    "match": {"teacher": matchT, "heldout": matchH},
    "bench": bench_stats,
    "per_question_positive_frac": float((per_q > 0).mean()),
}
with open(OUTDIR / "summary.json", "w") as f:
    json.dump(summary_json, f, indent=2, ensure_ascii=False, default=float)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def fig_scatter():
    panels = [
        ("teacher non-target", "teacher non-target", T, T["mask"]),
        ("held-out non-target", "heldout non-target", H, H["mask"]),
        ("training other", "pool other", P, P["mask"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True, sharey=True)
    for ax, (title, jkey, d, m) in zip(axes, panels):
        dr, df = dr_df(d)
        x = np.clip(dr[m], -1, 1)
        y = np.clip(df[m], -1, 1)
        hb = ax.hexbin(x, y, gridsize=70, extent=(-1, 1, -1, 1),
                       bins="log", cmap="viridis", mincnt=1, linewidths=0)
        ax.axhline(0, color="white", lw=0.8, alpha=0.8)
        ax.axvline(0, color="white", lw=0.8, alpha=0.8)
        j = joints[jkey]
        ax.set_title(f"{title}\nn={j['n']:,}")
        ax.text(0.03, 0.97,
                f"both improve {j['frac_both']*100:.1f}%\n"
                f"RKL only {j['frac_ronly']*100:.1f}%\n"
                f"FKL only {j['frac_fonly']*100:.1f}%\n"
                f"both worse {j['frac_neither']*100:.1f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.55, lw=0))
        ax.set_xlabel(r"$\Delta$RKL = RKL$_{arm}$ - RKL$_{base}$")
        if ax is axes[0]:
            ax.set_ylabel(r"$\Delta$FKL = FKL$_{arm}$ - FKL$_{base}$")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    cb = fig.colorbar(hb, ax=axes, shrink=0.85, pad=0.015)
    cb.set_label("log10(count)")
    fig.suptitle("LH-FKL per-position change; negative = closer to teacher; display clipped to [-1,1]",
                 fontsize=10, y=1.06)
    fig.savefig(OUTDIR / "fig_scatter_drkl_dfkl.png", bbox_inches="tight")
    plt.close(fig)


def fig_tail():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in [(axes[0], "r", r"$\Delta$RKL"),
                           (axes[1], "f", r"$\Delta$FKL")]:
        for name, color in [("teacher", "tab:red"), ("heldout", "tab:blue")]:
            t = tails[name][key]
            # reconstruct positive sorted values for cumulative curve
            d = T if name == "teacher" else H
            dr, df = dr_df(d)
            x = (dr if key == "r" else df)[d["mask"]]
            pos = np.sort(x[x > 0])[::-1]
            frac_all = np.arange(1, len(pos) + 1) / len(x)
            cum = np.cumsum(pos) / pos.sum()
            ax.plot(frac_all * 100, cum * 100, label=f"{name} (n={len(x):,})", color=color)
            ax.axvline(5, color=color, ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.01, 100)
        ax.set_ylim(0, 105)
        ax.set_xlabel("top % of all positions (sorted by positive change)")
        ax.set_ylabel("cumulative % of positive sum")
        ax.set_title(f"{label}: concentration of the worsening tail")
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Positive tail: how much of the mean worsening comes from the largest positions",
                 fontsize=10)
    fig.savefig(OUTDIR / "fig_positive_tail.png", bbox_inches="tight")
    plt.close(fig)


def fig_joint_bars():
    names = ["teacher non-target", "heldout non-target", "pool other"]
    cats = [("both", "both improve"), ("ronly", "RKL only"),
            ("fonly", "FKL only"), ("neither", "both worsen")]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (key, label) in enumerate(cats):
        vals = [joints[n][f"frac_{key}"] * 100 for n in names]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names])
    ax.set_ylabel("% of positions")
    ax.set_ylim(0, 70)
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    ax.set_title("Per-position joint outcome for LH-FKL (all non-target)")
    fig.savefig(OUTDIR / "fig_joint_bars.png", bbox_inches="tight")
    plt.close(fig)


def fig_covariates():
    items = [
        ("H_T - H_S", (T["ht"] - T["hs"])[T["mask"]],
         (H["ht"] - H["hs"])[H["mask"]], 0.0),
        ("log10(base RKL + 1e-6)", np.log10(T["r0"][T["mask"]] + 1e-6),
         np.log10(H["r0"][H["mask"]] + 1e-6), None),
        ("log10(base FKL + 1e-6)", np.log10(T["f0"][T["mask"]] + 1e-6),
         np.log10(H["f0"][H["mask"]] + 1e-6), None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (label, xt, xh, vline) in zip(axes, items):
        lo, hi = np.percentile(np.concatenate([xt, xh]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 80)
        ax.hist(xt, bins=bins, density=True, histtype="step", lw=1.5,
                color="tab:red", label="teacher")
        ax.hist(xh, bins=bins, density=True, histtype="step", lw=1.5,
                color="tab:blue", label="held-out")
        if vline is not None:
            ax.axvline(vline, color="gray", ls=":", lw=0.8)
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    fig.suptitle("Covariate distributions: teacher non-target vs held-out non-target", fontsize=10)
    fig.savefig(OUTDIR / "fig_covariate_dist.png", bbox_inches="tight")
    plt.close(fig)


fig_scatter()
fig_tail()
fig_joint_bars()
fig_covariates()
print(f"figures written to {OUTDIR}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pf(x):
    return f"{x*100:.1f}%"


def ff(x):
    return f"{x:+.4f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


L = []
w = L.append


def add_table(header, rows):
    w(table(header, rows))
    w("")


w("# LH-FKL 非目标结论翻转：逐位置归因（现有数据）")
w("")
w("生成时间：2026-11-29。数据：`outputs/bal_quad_20261128/eval/*position_kl.npz`。")
w("")
w("## TL;DR")
w("")
w(
    "1. **翻转的是 RKL，不是 FKL**。teacher non-target 的 mean ΔRKL = "
    f"{ff(joints['teacher non-target']['mean_r'])}（变差），heldout = "
    f"{ff(joints['heldout non-target']['mean_r'])}、pool other = "
    f"{ff(joints['pool other']['mean_r'])}（都改善）；FKL 三套都是改善。"
)
w(
    "2. **“两个均值都下降”不等于“大多数位置都双改善”**。teacher non-target 只有 "
    f"{pf(joints['teacher non-target']['frac_both'])} 的位置双改善，"
    f"{pf(joints['teacher non-target']['frac_neither'])} 的位置两个都变差；"
    f"heldout 是 {pf(joints['heldout non-target']['frac_both'])} / "
    f"{pf(joints['heldout non-target']['frac_neither'])}；pool 是 "
    f"{pf(joints['pool other']['frac_both'])} / {pf(joints['pool other']['frac_neither'])}。"
    "中位数 ΔRKL、ΔFKL 都≈0，均值完全由尾部驱动。"
    f"注意：teacher {pf(tails['teacher']['r']['pos_share'])} 的位置 ΔRKL>0，"
    f"heldout 也有 {pf(tails['heldout']['r']['pos_share'])}；RKL 改善位置的比例只差约 "
    f"{100*((1-tails['heldout']['r']['pos_share'])-(1-tails['teacher']['r']['pos_share'])):.1f} 个百分点，"
    "翻转来自改善位置的幅度，不是比例。"
)
w(
    "3. **teacher 的 RKL 变差是尾部现象**：按 ΔRKL 排序的前 5% 位置贡献了正变化总和的 "
    f"{pf(tails['teacher']['r']['top'][5.0]['share_pos'])}；把这 5% 去掉，"
    f"mean ΔRKL 从 {ff(tails['teacher']['r']['mean'])} 翻成 "
    f"{ff(tails['teacher']['r']['trim'][5.0])}。但 88% 的 teacher 轨迹平均 ΔRKL 仍为正，"
    "所以不是“几条坏轨迹”的问题。"
)
w(
    "4. **按 base RKL / base FKL / 熵差分层并重加权，只能解释约 20% 的差异**。"
    "3D 分层（base RKL×base FKL×gap）后，teacher 的调整后 mean ΔRKL 仍是 "
    f"{ff(strat3[5]['adjT_r'])}～{ff(strat3[3]['adjT_r'])}，heldout 仍是 "
    f"{ff(strat3[5]['adjH_r'])}；翻转在层内仍然存在。"
)
w(
    "5. **主要的分层内差异在 top1 match/mismatch**：teacher 的 match 位置（87.0%）"
    f"mean ΔRKL {ff(matchT['match']['dr'])}，mismatch（13.0%）"
    f"{ff(matchT['mismatch']['dr'])}；heldout 的 match（89.3%）"
    f"{ff(matchH['match']['dr'])}，mismatch（10.7%）{ff(matchH['mismatch']['dr'])}。"
    "heldout 的 mismatch 少数位置改善约 3.3 倍，而 teacher 的 match 多数位置恶化约 2.6 倍。"
)
w(
    "6. **下一步需要同题生成师生轨迹**。现有协变量不足以解释剩余差异；"
    "prompt/题目分布和 on-policy vs teacher-generated 状态（含长度）仍是候选。"
)
w("")
w("---")
w("")
w("## 1. 数据与口径")
w("")
w("- arm：LH-FKL（`bal_fkl_match_LH`）。")
w("- target：LH 象限（full-vocab `H_S<1` 且 `H_T>=1`）且 base RKL>0.2；"
  "non-target = 其余位置。")
w(f"- teacher non-target：n={joints['teacher non-target']['n']:,}；"
  f"heldout non-target：n={joints['heldout non-target']['n']:,}；"
  f"pool other：n={joints['pool other']['n']:,}。")
w("- Δ = arm − base；负 = 更接近 teacher。")
w("- “双改善”严格定义为 ΔRKL<0 且 ΔFKL<0；零算作未改善。")
w("- teacher/heldout 用 full-vocab 熵；pool 用 top-60 union 熵，pool 只作辅助检查。")
w("")
w("## 2. 逐位置联合分布")
w("")
w("![scatter](fig_scatter_drkl_dfkl.png)")
w("")
w("注：图中显示裁剪到 [-1,1]；四象限比例和均值用全量数据计算。")
w("")
rows = []
for name, j in joints.items():
    rows.append([
        name, f"{j['n']:,}", pf(j["frac_both"]), pf(j["frac_ronly"]),
        pf(j["frac_fonly"]), pf(j["frac_neither"]),
        ff(j["mean_r"]), ff(j["mean_f"]),
        f"{j['med_r']:+.4f} / {j['med_f']:+.4f}",
    ])
add_table(
    ["set", "n", "both improve", "RKL only", "FKL only", "both worsen",
     "mean ΔRKL", "mean ΔFKL", "median ΔRKL / ΔFKL"],
    rows,
)
w("读法：")
w("")
w("- teacher non-target 有 60.3% 的位置两个 KL 都变差；heldout/pool 也有约一半。"
  "均值改善来自少数大幅改善的位置，而不是多数位置。")
w("- high-KL 子集（base RKL>0.2）双改善比例高得多（teacher 44.4%，heldout 68.3%，"
  "pool 71.1%），但 teacher high-KL 仍有 40.7% 双变差，mean ΔRKL 仍为正。")
w("- 这回答了“有多少位置真的两者都下降”：teacher 只有 21.1%，heldout 26.1%，"
  "pool 26.2%（全 non-target）；即使 heldout/pool 的均值双改善，也只有约四分之一的位置双改善。")
w("")
w("## 3. 少数大幅恶化位置对均值的贡献")
w("")
w("![tail](fig_positive_tail.png)")
w("")
rows = []
for name, dname in [("teacher", "teacher"), ("heldout", "held-out"), ("pool", "pool other")]:
    for key, label in [("r", "ΔRKL"), ("f", "ΔFKL")]:
        t = tails[name][key]
        rows.append([
            dname, label, ff(t["mean"]), pf(t["pos_share"]),
            pf(t["top"][1.0]["share_pos"]), pf(t["top"][5.0]["share_pos"]),
            ff(t["top"][5.0]["to_mean"]), ff(t["trim"][5.0]),
        ])
add_table(
    ["set", "metric", "mean", "positive share",
     "top 1% of all positions: share of pos sum",
     "top 5% of all positions: share of pos sum",
     "top 5% of all positions: contribution to mean",
     "trimmed mean (remove top 5% of all positions)"],
    rows,
)
w("关键：")
w("")
w(f"- teacher ΔRKL 的 mean 是 {ff(tails['teacher']['r']['mean'])}；"
  f"按 ΔRKL 排序的前 5% 位置贡献 {pf(tails['teacher']['r']['top'][5.0]['share_pos'])} 的正变化总和，"
  f"去掉它们后 mean 变成 {ff(tails['teacher']['r']['trim'][5.0])}。"
  "也就是说，teacher 的“RKL 变差”是由约 5% 的大幅恶化位置驱动的。")
w(f"- heldout ΔRKL 的 mean 是 {ff(tails['heldout']['r']['mean'])}；"
  f"去掉前 5% 后反而更负（{ff(tails['heldout']['r']['trim'][5.0])}），"
  "说明改善是广泛的，不是少数位置撑起来的。")
w("- FKL 在 teacher 和 heldout 上都是改善；去掉正尾后更负，FKL 的改善比较稳健。")
w(f"- 注意：teacher {pf(tails['teacher']['r']['pos_share'])} 的位置 ΔRKL>0，"
  f"heldout 也有 {pf(tails['heldout']['r']['pos_share'])}；RKL 改善位置的比例只差约 "
  f"{100*((1-tails['heldout']['r']['pos_share'])-(1-tails['teacher']['r']['pos_share'])):.1f} 个百分点，"
  "均值翻转主要来自改善位置的幅度差异（heldout 的负尾更重），"
  "而不是“heldout 更多位置改善”。")
w("")
w("## 4. 逐轨迹稳健性")
w("")
rows = []
for name, label in [("teacher", "teacher"), ("heldout", "held-out"), ("pool", "pool other")]:
    tr = trajs[name]
    rows.append([
        label, tr["n"], pf(tr["frac_r_neg"]), pf(tr["frac_f_neg"]),
        pf(tr["frac_both"]), pf(tr["frac_neither"]),
        f"{tr['med_r']:+.4f} / {tr['med_f']:+.4f}",
    ])
add_table(
    ["set", "n traj", "traj mean ΔRKL<0", "traj mean ΔFKL<0",
     "both improve", "both worsen", "median traj ΔRKL / ΔFKL"],
    rows,
)
w("teacher 400 条轨迹里 88% 的平均 ΔRKL 为正；heldout 64 条里 88% 为负、100% 的 ΔFKL 为负；"
  "pool 64 条里 86% 的 ΔRKL 为负。翻转在轨迹级也是系统性的，不是少数轨迹。")
w("")
w("## 5. 分层与重加权")
w("")
w("### 5.1 分层变量的分布")
w("")
rows = []
for col in cov_cols:
    a = cov_T[col]
    b = cov_H[col]
    rows.append([
        col,
        f"{a['mean']:+.3f} / {b['mean']:+.3f}",
        f"{a['median']:+.3f} / {b['median']:+.3f}",
        f"{a['p25']:+.3f} / {b['p25']:+.3f}",
        f"{a['p75']:+.3f} / {b['p75']:+.3f}",
        f"{a['p90']:+.3f} / {b['p90']:+.3f}",
    ])
add_table(
    ["covariate (teacher / held-out)", "mean", "median", "p25", "p75", "p90"],
    rows,
)
w("![cov](fig_covariate_dist.png)")
w("")
w("teacher 的 base RKL 和 H_S 更高、gap 更负；base FKL 两套均值接近但分布形状不同。"
  "heldout 更集中在 0 附近，teacher 的高 KL 尾部更重。"
  "所以两套轨迹的“位置类型”确实不同，但差异能否解释翻转要看重加权结果。")
w("")
w("### 5.2 一维重加权（teacher 调到 heldout 的分层权重）")
w("")
rows = []
for name, s in strat1.items():
    if s is None:
        continue
    red_r = 100 * (1 - s["diff_r"] / (tails["teacher"]["r"]["mean"] - tails["heldout"]["r"]["mean"]))
    red_f = 100 * (1 - s["diff_f"] / (tails["teacher"]["f"]["mean"] - tails["heldout"]["f"]["mean"]))
    rows.append([
        name, s["n_strata"],
        f"{ff(s['adjT_r'])} / {ff(s['adjT_f'])}",
        f"{ff(s['diff_r'])} / {ff(s['diff_f'])}",
        f"{red_r:+.1f}% / {red_f:+.1f}%",
    ])
add_table(
    ["covariate", "common strata", "adjusted teacher ΔRKL / ΔFKL",
     "teacher−heldout diff ΔRKL / ΔFKL", "reduction RKL / FKL"],
    rows,
)
w("gap 是单变量里解释力最强的（RKL ↓18.2%，FKL ↓29.5%），"
  "base RKL / base FKL 只有约 7–9%；H_S、H_T、ps1、pt1 也解释不了多少。")
w("")
w("### 5.3 三维重加权（base RKL × base FKL × gap）")
w("")
rows = []
for nb, s in strat3.items():
    red_r = 100 * (1 - s["diff_r"] / (tails["teacher"]["r"]["mean"] - tails["heldout"]["r"]["mean"]))
    red_f = 100 * (1 - s["diff_f"] / (tails["teacher"]["f"]["mean"] - tails["heldout"]["f"]["mean"]))
    rows.append([
        nb, s["n_strata"],
        f"{s['covered_T']:,} / {s['covered_H']:,}",
        f"{ff(s['adjT_r'])} / {ff(s['adjT_f'])}",
        f"{ff(s['diff_r'])} / {ff(s['diff_f'])}",
        f"{red_r:+.1f}% / {red_f:+.1f}%",
    ])
add_table(
    ["bins per covariate", "common strata", "covered teacher / heldout",
     "adjusted teacher ΔRKL / ΔFKL", "teacher−heldout diff", "reduction RKL / FKL"],
    rows,
)
w("即使 5×5×5 分层，teacher 调整后的 mean ΔRKL 仍是 "
  f"{ff(strat3[5]['adjT_r'])}（正），heldout 仍是 {ff(strat3[5]['adjH_r'])}（负）；"
  "diff 只缩小约 23%/14%。**翻转在层内仍然存在。**")
w("")
w("### 5.4 每个 base RKL 分箱的均值与权重")
w("")
rows = []
for r in rkl_bins:
    rows.append([
        f"[{r['lo']:.2f}, {r['hi']:.2f}]",
        f"{r['n_teacher']:,} / {pf(r['frac_teacher'])}",
        f"{r['n_heldout']:,} / {pf(r['frac_heldout'])}",
        f"{ff(r['dr_teacher'])} / {ff(r['df_teacher'])}",
        f"{ff(r['dr_heldout'])} / {ff(r['df_heldout'])}",
    ])
add_table(
    ["log10 base RKL bin", "teacher n / frac", "heldout n / frac",
     "teacher ΔRKL / ΔFKL", "heldout ΔRKL / ΔFKL"],
    rows,
)
w("teacher 在 base RKL 较高的 bin 6–8 有明显正 ΔRKL；heldout 在同一批 bin 的均值明显更小，"
  "最高 bin 9 两套都强改善，但 heldout 改善更大。重加权只能减少 teacher 在高 bin 的权重，"
  "不能改变 bin 内的符号，所以调整后 teacher 仍为正。")
w("")
w("### 5.5 每个 gap 分箱的均值与权重")
w("")
rows = []
for r in gap_bins:
    rows.append([
        r["label"],
        f"{r['n_teacher']:,} / {pf(r['frac_teacher'])}",
        f"{r['n_heldout']:,} / {pf(r['frac_heldout'])}",
        f"{ff(r['dr_teacher'])} / {ff(r['df_teacher'])}",
        f"{ff(r['dr_heldout'])} / {ff(r['df_heldout'])}",
    ])
add_table(
    ["gap H_T−H_S bin", "teacher n / frac", "heldout n / frac",
     "teacher ΔRKL / ΔFKL", "heldout ΔRKL / ΔFKL"],
    rows,
)
w("teacher 在 gap<−0.04 的负 gap 区间占约 31%，heldout 只有约 16%；"
  "heldout 在 gap 0～0.03 占 28.3%，teacher 只有 9.1%。负 gap 区间 teacher 的 ΔRKL 偏正，"
  "这是 gap 重加权能解释约 18–30% 差异的原因。但在 −0.539～−0.217 这一层，"
  "teacher 仍是 +0.193，而 heldout 是 −0.238，符号差异在层内仍然存在。")
w("")
w("## 6. 哪些位置造成翻转：top1 match / mismatch")
w("")
rows = []
for setname, md in [("teacher", matchT), ("held-out", matchH)]:
    for key in ["match", "mismatch", "net"]:
        r = md[key]
        rows.append([
            setname, key, f"{r['n']:,}", pf(r["frac"]),
            ff(r["dr"]), ff(r["df"]),
            ff(r["frac"] * r["dr"]), ff(r["frac"] * r["df"]),
        ])
add_table(
    ["set", "category", "n", "fraction", "mean ΔRKL", "mean ΔFKL",
     "contribution to net ΔRKL", "contribution to net ΔFKL"],
    rows,
)
w("这是最清楚的“哪些位置”答案：")
w("")
w(f"- teacher：match 占 87.0%，mean ΔRKL {ff(matchT['match']['dr'])}；"
  f"mismatch 占 13.0%，mean ΔRKL {ff(matchT['mismatch']['dr'])}。"
  f"净 +0.055 = 0.870×(+0.104) + 0.130×(−0.271)。")
w(f"- heldout：match 占 89.3%，mean ΔRKL {ff(matchH['match']['dr'])}；"
  f"mismatch 占 10.7%，mean ΔRKL {ff(matchH['mismatch']['dr'])}。"
  f"净 −0.060 = 0.893×(+0.039) + 0.107×(−0.890)。")
w("- 两套的 match 比例差不多（87.0% vs 89.3%），所以不是“teacher 的错配位置更多”造成的；"
  "而是 **heldout 的 mismatch 少数位置改善大得多（−0.890 vs −0.271），"
  "同时 teacher 的 match 多数位置恶化更大（+0.104 vs +0.039）**。")
w("- 换句话说：翻转不是某一类位置“只有 teacher 有”，而是同一类位置上的幅度差异。"
  "这也是为什么按 base RKL/FKL/gap 重加权只能解释约 20%：它在 match 类别内部仍然存在。")
w("")
w("## 7. 长度 / 相对位置 / benchmark 检查")
w("")
w(f"- 轨迹平均长度：teacher {T_LEN.mean():.0f}，heldout {H_LEN.mean():.0f}，"
  f"pool {P_LEN.mean():.0f}；位置加权的平均长度 teacher {T_LEN[T['ids']][T['mask']].mean():.0f}，"
  f"heldout {H_LEN[H['ids']][H['mask']].mean():.0f}。teacher 明显更长。")
w("- 但按相对位置十分位看，teacher 的 mean ΔRKL 在所有十分位都是正的"
  "（约 +0.047～+0.069）；heldout 在所有十分位都是负的（约 −0.0005～−0.144）。"
  "所以不是“teacher 的后半段更多”造成的；每个相对位置上都存在差异。")
w("- teacher 三个 benchmark 都是正 ΔRKL："
  + "，".join(f"{b['bench']} {ff(b['dr'])}" for b in bench_stats)
  + f"；92% 的题目平均 ΔRKL 为正。不是某一个 benchmark 驱动的。")
w("- heldout 64 条轨迹中 88% 的平均 ΔRKL 为负、100% 的平均 ΔFKL 为负；"
  "pool 64 条中 86% 的 ΔRKL 为负。也不是少数轨迹。")
w("")
w("## 8. 结论与下一步")
w("")
w("**结论**：")
w("")
w("1. 翻转是真实的、系统性的：teacher 60.3% 的位置双变差，88% 的轨迹平均 ΔRKL 为正；"
  "heldout/pool 则大多数轨迹平均改善。")
w("2. 均值由尾部驱动：teacher 的 RKL 变差主要由按 ΔRKL 排序的前 5% 位置贡献；"
  "去掉它们后均值翻负。但轨迹级仍然 88% 为正，所以不是“几条坏轨迹”。")
w("3. “双改善”在逐位置意义上很弱：teacher 只有 21.1% 的位置双改善，heldout/pool 约 26%；"
  "即使 heldout/pool 的均值双改善，也有约一半位置双变差。")
w("4. base RKL / base FKL / gap 的分层重加权只能解释约 20%；层内翻转仍在。"
  "gap 是单变量里最强的（FKL 约 30%，RKL 约 18%）。")
w("5. 最强的分层内信号是 top1 match/mismatch：两套都在 match 上变差、在 mismatch 上改善，"
  "但 heldout 的 mismatch 改善约 3.3 倍，teacher 的 match 恶化约 2.6 倍。")
w("")
w("**下一步：同题生成师生轨迹**")
w("")
w("- 取同一批题目（例如 16 个训练 query + 40 道 AIME/AMC），"
  "分别用 teacher（Qwen3-4B-Instruct-2507）和 student（Qwen3-1.7B base，"
  "以及 LH-FKL arm）生成 n=4、T=1、相同 prompt 模板、相同 max length（如 16k）的轨迹。")
w("- 在两边都算 LH-FKL 的逐位置 ΔRKL/ΔFKL；按题目配对，按长度/相对位置分层。")
w("- 如果同题同长度后翻转消失 → 主要是 prompt/长度差异；"
  "如果仍然翻转 → 是 on-policy vs teacher-generated 状态分布（或模型特定状态）造成的。")
w("- 建议同时做一个“同题、同长度截断”的控制：把 teacher 和 student 都截到相同 token 预算，"
  "再看 top1 match/mismatch 的幅度差异是否还在。")
w("- 当前会话没有可用 GPU（`torch.cuda=False`），所以同题生成需要换到 GPU 机器；"
  "本报告只用了已有的逐位置数据。")
w("")
w("## 9. 产物")
w("")
w("- 图：`fig_scatter_drkl_dfkl.png`、`fig_positive_tail.png`、`fig_joint_bars.png`、"
  "`fig_covariate_dist.png`。")
w("- 表：`strata_base_rkl.csv`、`strata_base_fkl.csv`、`strata_gap.csv`。")
w("- 汇总：`summary.json`。")
w("- 脚本：`scripts/analysis/analyze_lh_fkl_flip.py`；"
  "重新生成：`python -I scripts/analysis/analyze_lh_fkl_flip.py`。")
w("")

(OUTDIR / "REPORT_zh.md").write_text("\n".join(L), encoding="utf-8")
print(f"wrote {OUTDIR / 'REPORT_zh.md'} ({len(L)} lines)")
