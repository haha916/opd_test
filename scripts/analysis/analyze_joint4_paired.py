#!/usr/bin/env python
"""Paired (same-position) RKL vs FKL analysis for the joint4 experiment.

The 2026-11-28 balanced-quadrant run trained RKL and FKL arms on two
*different* position sets (17-60% overlap), so its RKL-vs-FKL comparison is
between-group.  The 2026-11-29 joint4 run trains both losses on exactly the
same ``bal_joint4_{HL,LH}`` positions, so every evaluation position gives a
paired observation.

For each pair (quadrant Q with arms Q-RKL and Q-FKL) and each evaluation
position we compute

    dRKL_a = rkl_base - rkl_a          (positive = KL reduced)
    dFKL_a = fkl_base  - fkl_a

and the paired arm contrasts

    cRKL = dRKL_rkl - dRKL_fkl         (>0: RKL arm reduced RKL more)
    cFKL = dFKL_rkl - dFKL_fkl         (<0: FKL arm reduced FKL more)

Under the "HL -> RKL, LH -> FKL" direction-matching hypothesis the loss-
matched arm should specialise on its own metric in its own quadrant.

The same contrasts are computed on three evaluation grids:

* ``pool_insample``  - the 64-trajectory pool positions that the arm was
  actually trained on (``bal_joint4_Q`` flag), plus the rest of the pool;
* ``heldout``        - per-position KL on the 64 held-out repl trajectories;
* ``teacher``        - per-position KL on teacher-generated aime24/25/amc23
  trajectories.

Every grid is stratified by base entropy quadrant (H_S/H_T > 1), by base KL
quintiles (RKL / FKL / total) and teacher benchmark, and the arm contrast is
also estimated with an ANCOVA that controls for base RKL and FKL.

Only numpy is required.

Example:
  python -I scripts/analysis/analyze_joint4_paired.py \
    --pool-npz outputs/bal_joint4_20261129/eval/pool_position_kl.npz \
    --heldout-npz outputs/bal_joint4_20261129/eval/holdout_position_kl.npz \
    --teacher-npz outputs/bal_joint4_20261129/eval/teacher_position_kl.npz \
    --train-npz tasks/joint4_paired_20261129/positions.npz \
    --config tasks/joint4_paired_20261129/config.json \
    --out-dir outputs/bal_joint4_20261129/paired_analysis
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

QUAD_NAMES = ("LL", "LH", "HL", "HH")  # code = 2*(hs>1) + (ht>1)
QUAD_THRESH = 1.0
Z95 = 1.959963984540054


# --------------------------------------------------------------------------
# basic stats
# --------------------------------------------------------------------------
def paired_stats(x):
    """Mean/median/CI/sign stats for a per-position difference array."""
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    pos = int((x > 0).sum())
    neg = int((x < 0).sum())
    nz = pos + neg
    z = (pos - neg) / math.sqrt(nz) if nz else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n": n,
        "mean": m,
        "median": float(np.median(x)),
        "sd": sd,
        "se": se,
        "ci_lo": m - Z95 * se,
        "ci_hi": m + Z95 * se,
        "frac_pos": pos / n,
        "frac_neg": neg / n,
        "dz": m / sd if sd > 0 else 0.0,
        "sign_p": p,
    }


def quintile_masks(x, n_bins=5):
    """Return list of boolean masks for quantile bins of finite x."""
    ok = np.isfinite(x)
    lo = float(np.min(x[ok]))
    hi = float(np.max(x[ok]))
    edges = np.quantile(x[ok], np.linspace(0, 1, n_bins + 1)[1:-1])
    edges = np.unique(np.concatenate(([lo], edges, [hi])))
    masks, labels = [], []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        m = ok & (x >= a)
        if i < len(edges) - 2:
            m &= x < b
        masks.append(m)
        labels.append(f"Q{i + 1}[{a:.3f},{b:.3f})")
    return masks, labels


def ols_hc1(X, y):
    """OLS with HC1 robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    ss_res = float(resid @ resid)
    yc = y - y.mean()
    ss_tot = float(yc @ yc)
    meat = X.T @ (X * (resid ** 2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv * (n / (n - k))
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, 0.0)
    p = np.array([math.erfc(abs(v) / math.sqrt(2.0)) for v in t])
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return beta, se, t, p, r2


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------
def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def quad_codes(hs, ht, thresh=QUAD_THRESH):
    hs = np.asarray(hs, dtype=np.float64)
    ht = np.asarray(ht, dtype=np.float64)
    return (2 * (hs > thresh) + (ht > thresh)).astype(np.uint8)


def align_by_key(train, traj, pos):
    """Return index into train for every (traj, pos), or raise."""
    if (len(train["traj"]) == len(traj)
            and np.array_equal(train["traj"], traj)
            and np.array_equal(train["pos"], pos)):
        return np.arange(len(traj), dtype=np.int64)
    tmax = int(max(train["traj"].max(), traj.max())) + 1
    pmax = int(max(train["pos"].max(), pos.max())) + 1
    key_train = train["traj"].astype(np.int64) * pmax + train["pos"]
    key_eval = traj.astype(np.int64) * pmax + pos
    order = np.argsort(key_train)
    sorted_keys = key_train[order]
    idx = np.searchsorted(sorted_keys, key_eval)
    idx = np.clip(idx, 0, len(sorted_keys) - 1)
    if not np.all(sorted_keys[idx] == key_eval):
        raise SystemExit("eval (traj,pos) not found in train positions npz")
    return order[idx]


def build_pairs(config):
    arms = config["arms"]
    by_quad = {}
    for label, spec in arms.items():
        by_quad.setdefault(spec["quadrant"], {})[spec["loss"]] = {
            "label": label, "model": spec["model"],
            "flag": spec["flag"],
        }
    pairs = []
    for q in ("HH", "HL", "LH", "LL"):
        d = by_quad.get(q, {})
        if "rkl" in d and "fkl" in d:
            pairs.append({
                "pair": f"{q}-paired",
                "quadrant": q,
                "rkl_model": d["rkl"]["model"],
                "fkl_model": d["fkl"]["model"],
                "rkl_label": d["rkl"]["label"],
                "fkl_label": d["fkl"]["label"],
                "flag": d["rkl"]["flag"],
            })
    if not pairs:
        raise SystemExit("config has no quadrant with both RKL and FKL arms")
    return pairs


def load_pool(path, train, pairs):
    d = load_npz(path)
    traj, pos = d["traj"], d["pos"]
    tidx = align_by_key(train, traj, pos)
    out = {
        "name": "pool",
        "traj": traj, "pos": pos,
        "rkl_base": d["rkl_base"], "fkl_base": d["fkl_base"],
        "hs": train["hs"][tidx], "ht": train["ht"][tidx],
        "entropy_source": "union_top60",
        "arms": {},
        "extra_mask": {},
    }
    for q in ("HH", "HL", "LH", "LL"):
        if q in pairs_by_quad(pairs):
            flag = pairs_by_quad(pairs)[q]["flag"]
            out["extra_mask"][q] = np.asarray(train[flag], dtype=bool)[tidx]
    return out


def pairs_by_quad(pairs):
    return {p["quadrant"]: p for p in pairs}


def load_eval_grid(path, name, pairs, train=None):
    d = load_npz(path)
    if name == "pool":
        out = load_pool(path, train, pairs)
    else:
        if "hs_base" in d:
            hs, ht = d["hs_base"], d["ht_base"]
            src = "full_vocab"
        elif train is not None:
            tidx = align_by_key(train, d["traj"], d["pos"])
            hs, ht = train["hs"][tidx], train["ht"][tidx]
            src = "union_top60"
        else:
            hs = ht = None
            src = "none"
        out = {
            "name": name,
            "rkl_base": d["rkl_base"], "fkl_base": d["fkl_base"],
            "hs": hs, "ht": ht, "entropy_source": src,
            "arms": {},
        }
        if "bench_id" in d:
            out["bench_id"] = d["bench_id"]
            out["benches"] = [str(b) for b in d["benches"]]
        if "traj" in d:
            out["traj"], out["pos"] = d["traj"], d["pos"]
        if "row" in d:
            out["row"], out["pos"] = d["row"], d["pos"]
    for p in pairs:
        for key, m in (("rkl", p["rkl_model"]), ("fkl", p["fkl_model"])):
            rk, fk = f"rkl_{m}", f"fkl_{m}"
            if rk not in d or fk not in d:
                raise SystemExit(f"{path} lacks {rk}/{fk}")
            out["arms"].setdefault(m, {})["rkl"] = d[rk]
            out["arms"][m]["fkl"] = d[fk]
    return out


# --------------------------------------------------------------------------
# contrast computation
# --------------------------------------------------------------------------
def pair_arrays(grid, p):
    """Per-position base/arm values and paired contrasts for one pair."""
    rb = np.asarray(grid["rkl_base"], dtype=np.float64)
    fb = np.asarray(grid["fkl_base"], dtype=np.float64)
    ar = grid["arms"][p["rkl_model"]]
    af = grid["arms"][p["fkl_model"]]
    rr = np.asarray(ar["rkl"], dtype=np.float64)
    rf = np.asarray(ar["fkl"], dtype=np.float64)
    fr = np.asarray(af["rkl"], dtype=np.float64)
    ff = np.asarray(af["fkl"], dtype=np.float64)
    valid = np.isfinite(rb) & np.isfinite(fb) & np.isfinite(rr) & np.isfinite(rf) \
        & np.isfinite(fr) & np.isfinite(ff)
    d_rkl_rkl = rb - rr
    d_rkl_fkl = rb - fr
    d_fkl_rkl = fb - rf
    d_fkl_fkl = fb - ff
    return {
        "valid": valid,
        "rkl_base": rb, "fkl_base": fb,
        "rkl_rkl": rr, "rkl_fkl": fr,
        "fkl_rkl": rf, "fkl_fkl": ff,
        "d_rkl_rkl": d_rkl_rkl, "d_rkl_fkl": d_rkl_fkl,
        "d_fkl_rkl": d_fkl_rkl, "d_fkl_fkl": d_fkl_fkl,
        "c_rkl": d_rkl_rkl - d_rkl_fkl,   # >0: RKL arm reduced RKL more
        "c_fkl": d_fkl_rkl - d_fkl_fkl,   # <0: FKL arm reduced FKL more
    }


def subset_specs(grid, p):
    """(subset_name, mask) list for the overall table."""
    n = len(grid["rkl_base"])
    specs = []
    if grid["name"] == "pool":
        flag = grid["extra_mask"].get(p["quadrant"])
        if flag is None:
            raise SystemExit(f"missing pool flag for {p['quadrant']}")
        codes = quad_codes(grid["hs"], grid["ht"])
        tq = codes == QUAD_NAMES.index(p["quadrant"])
        specs = [
            ("all", np.ones(n, dtype=bool)),
            ("insample", flag),
            ("insample_target_quad", flag & tq),
            ("pool_rest", ~flag),
        ]
    else:
        specs = [("all", np.ones(n, dtype=bool))]
        if grid["hs"] is not None:
            codes = quad_codes(grid["hs"], grid["ht"])
            tq = codes == QUAD_NAMES.index(p["quadrant"])
            specs += [("target_quad", tq), ("other_quad", ~tq)]
    return specs


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


# --------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-npz", required=True)
    ap.add_argument("--heldout-npz", required=True)
    ap.add_argument("--teacher-npz", default=None)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    pairs = build_pairs(config)
    train = load_npz(args.train_npz)

    grids = []
    for path, name in ((args.pool_npz, "pool"),
                       (args.heldout_npz, "heldout"),
                       (args.teacher_npz, "teacher")):
        if not path or not Path(path).exists():
            continue
        grids.append(load_eval_grid(path, name, pairs, train))

    rows, quad_rows, kl_rows, bench_rows, anc_rows = [], [], [], [], []
    per_position_tables = {}

    for grid in grids:
        codes = (quad_codes(grid["hs"], grid["ht"])
                 if grid["hs"] is not None else None)
        for p in pairs:
            A = pair_arrays(grid, p)
            valid = A["valid"]
            tq = (codes == QUAD_NAMES.index(p["quadrant"])) if codes is not None \
                else np.zeros(len(valid), dtype=bool)

            # ---------------- overall / predefined subsets ----------------
            for sname, smask in subset_specs(grid, p):
                m = smask & valid
                if not m.any():
                    continue
                for metric, c, dmat in (
                        ("rkl", A["c_rkl"], A["d_rkl_rkl"]),
                        ("fkl", A["c_fkl"], A["d_fkl_rkl"])):
                    c_other = A["c_fkl"] if metric == "rkl" else A["c_rkl"]
                    if metric == "rkl":
                        base = A["rkl_base"][m]
                        a_rkl = A["rkl_rkl"][m]
                        a_fkl = A["rkl_fkl"][m]
                        d_rkl_arm = A["d_rkl_rkl"][m]
                        d_fkl_arm = A["d_rkl_fkl"][m]
                    else:
                        base = A["fkl_base"][m]
                        a_rkl = A["fkl_rkl"][m]
                        a_fkl = A["fkl_fkl"][m]
                        d_rkl_arm = A["d_fkl_rkl"][m]
                        d_fkl_arm = A["d_fkl_fkl"][m]
                    st = paired_stats(c[m])
                    st_other = paired_stats(c_other[m])
                    base_mean = float(base.mean())
                    arm_rkl_mean = float(a_rkl.mean())
                    arm_fkl_mean = float(a_fkl.mean())
                    rows.append({
                        "dataset": grid["name"], "pair": p["pair"],
                        "subset": sname, "metric": metric,
                        "n": st["n"], "base_mean": base_mean,
                        "arm_rkl_mean": arm_rkl_mean,
                        "arm_fkl_mean": arm_fkl_mean,
                        "red_rkl": (base_mean - arm_rkl_mean) / base_mean
                        if base_mean > 0 else 0.0,
                        "red_fkl": (base_mean - arm_fkl_mean) / base_mean
                        if base_mean > 0 else 0.0,
                        "paired_mean": st["mean"], "paired_median": st["median"],
                        "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                        "frac_pos": st["frac_pos"], "frac_neg": st["frac_neg"],
                        "dz": st["dz"], "sign_p": st["sign_p"],
                        "other_metric_paired_mean": st_other["mean"],
                        "other_metric_ci_lo": st_other["ci_lo"],
                        "other_metric_ci_hi": st_other["ci_hi"],
                    })
                    if metric == "fkl":
                        pass

            # ---------------- by evaluated-position quadrant ----------------
            if codes is not None:
                if grid["name"] == "pool":
                    base_mask = grid["extra_mask"][p["quadrant"]] & valid
                else:
                    base_mask = valid
                for qi, qname in enumerate(QUAD_NAMES):
                    m = base_mask & (codes == qi)
                    if not m.any():
                        continue
                    for metric, c in (("rkl", A["c_rkl"]), ("fkl", A["c_fkl"])):
                        st = paired_stats(c[m])
                        quad_rows.append({
                            "dataset": grid["name"], "pair": p["pair"],
                            "eval_quadrant": qname, "metric": metric,
                            "n": st["n"], "paired_mean": st["mean"],
                            "paired_median": st["median"],
                            "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                            "frac_pos": st["frac_pos"],
                            "sign_p": st["sign_p"],
                        })

            # ---------------- base-KL quintiles ----------------
            if grid["name"] == "pool":
                qmask_base = grid["extra_mask"][p["quadrant"]]
            else:
                qmask_base = tq
            qmask = qmask_base & valid
            if qmask.any():
                rkl_base = A["rkl_base"]
                fkl_base = A["fkl_base"]
                total = rkl_base + fkl_base
                for strat_name, arr in (("rkl_base", rkl_base),
                                        ("fkl_base", fkl_base),
                                        ("total_base", total)):
                    x = arr[qmask]
                    if not np.isfinite(x).any():
                        continue
                    masks, labels = quintile_masks(x)
                    idx_q = np.where(qmask)[0]
                    for bmask, blab in zip(masks, labels):
                        m = np.zeros_like(valid)
                        m[idx_q[bmask]] = True
                        if not m.any():
                            continue
                        for metric, c in (("rkl", A["c_rkl"]),
                                          ("fkl", A["c_fkl"])):
                            st = paired_stats(c[m])
                            kl_rows.append({
                                "dataset": grid["name"], "pair": p["pair"],
                                "subset": "target_quad"
                                if grid["name"] != "pool" else "insample",
                                "stratifier": strat_name, "stratum": blab,
                                "metric": metric, "n": st["n"],
                                "paired_mean": st["mean"],
                                "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                                "frac_pos": st["frac_pos"],
                                "sign_p": st["sign_p"],
                            })

            # ---------------- teacher benchmarks ----------------
            if grid["name"] == "teacher":
                bid = grid["bench_id"]
                for sname, smask in (("all", np.ones_like(valid)),
                                     ("target_quad", tq)):
                    m0 = smask & valid
                    for bi, bname in enumerate(grid["benches"]):
                        m = m0 & (bid == bi)
                        if not m.any():
                            continue
                        for metric, c in (("rkl", A["c_rkl"]),
                                          ("fkl", A["c_fkl"])):
                            st = paired_stats(c[m])
                            bench_rows.append({
                                "dataset": "teacher", "pair": p["pair"],
                                "subset": sname, "benchmark": bname,
                                "metric": metric, "n": st["n"],
                                "paired_mean": st["mean"],
                                "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                                "frac_pos": st["frac_pos"],
                                "sign_p": st["sign_p"],
                            })

            # ---------------- ANCOVA on the paired contrast ----------------
            if grid["name"] == "pool":
                anc_specs = [("insample", grid["extra_mask"][p["quadrant"]]),
                             ("all", np.ones_like(valid))]
            else:
                anc_specs = [("target_quad", tq),
                             ("all", np.ones_like(valid))]
            for sname, smask in anc_specs:
                m = smask & valid
                if m.sum() < 50:
                    continue
                rb = A["rkl_base"][m]
                fb = A["fkl_base"][m]
                y_rkl = A["c_rkl"][m]
                y_fkl = A["c_fkl"][m]
                for metric, y in (("rkl", y_rkl), ("fkl", y_fkl)):
                    for model_name, cols in (
                            ("cov_rkl_fkl", (rb, fb)),
                            ("cov_total", (rb + fb,))):
                        X = np.column_stack([np.ones_like(rb), *cols])
                        beta, se, t, pv, r2 = ols_hc1(X, y)
                        rec = {
                            "dataset": grid["name"], "pair": p["pair"],
                            "subset": sname, "metric": metric,
                            "model": model_name, "n": int(m.sum()),
                            "intercept": beta[0],
                            "beta_total_kl": beta[1] if model_name == "cov_total"
                            else None,
                            "beta_rkl_base": beta[1] if model_name == "cov_rkl_fkl"
                            else None,
                            "beta_fkl_base": beta[2] if model_name == "cov_rkl_fkl"
                            else None,
                            "se_intercept": se[0],
                            "se_total_kl": se[1] if model_name == "cov_total"
                            else None,
                            "se_rkl_base": se[1] if model_name == "cov_rkl_fkl"
                            else None,
                            "se_fkl_base": se[2] if model_name == "cov_rkl_fkl"
                            else None,
                            "p_intercept": pv[0],
                            "p_total_kl": pv[1] if model_name == "cov_total"
                            else None,
                            "p_rkl_base": pv[1] if model_name == "cov_rkl_fkl"
                            else None,
                            "p_fkl_base": pv[2] if model_name == "cov_rkl_fkl"
                            else None,
                            "r2": r2,
                        }
                        anc_rows.append(rec)

            # ---------------- per-position export (heldout only) ------------
            if grid["name"] == "heldout" and "traj" in grid:
                tab = {
                    "traj": grid["traj"].astype(np.int32),
                    "pos": grid["pos"].astype(np.int32),
                    "quad_code": codes.astype(np.uint8),
                    "rkl_base": A["rkl_base"].astype(np.float32),
                    "fkl_base": A["fkl_base"].astype(np.float32),
                    "valid": valid,
                }
                for model in (p["rkl_model"], p["fkl_model"]):
                    tab[f"rkl_{model}"] = grid["arms"][model]["rkl"].astype(
                        np.float32)
                    tab[f"fkl_{model}"] = grid["arms"][model]["fkl"].astype(
                        np.float32)
                    tab[f"d_rkl_{model}"] = (A["rkl_base"] - np.asarray(
                        grid["arms"][model]["rkl"], dtype=np.float64)).astype(
                        np.float32)
                    tab[f"d_fkl_{model}"] = (A["fkl_base"] - np.asarray(
                        grid["arms"][model]["fkl"], dtype=np.float64)).astype(
                        np.float32)
                per_position_tables[p["pair"]] = tab

    # ------------------------------------------------------------------
    # write CSVs
    # ------------------------------------------------------------------
    def write_csv(path, records, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in records:
                w.writerow(r)

    write_csv(out_dir / "paired_overall.csv", rows, [
        "dataset", "pair", "subset", "metric", "n", "base_mean",
        "arm_rkl_mean", "arm_fkl_mean", "red_rkl", "red_fkl",
        "paired_mean", "paired_median", "ci_lo", "ci_hi",
        "frac_pos", "frac_neg", "dz", "sign_p",
        "other_metric_paired_mean", "other_metric_ci_lo",
        "other_metric_ci_hi"])
    write_csv(out_dir / "paired_by_eval_quadrant.csv", quad_rows, [
        "dataset", "pair", "eval_quadrant", "metric", "n",
        "paired_mean", "paired_median", "ci_lo", "ci_hi",
        "frac_pos", "sign_p"])
    write_csv(out_dir / "paired_by_base_kl_quintile.csv", kl_rows, [
        "dataset", "pair", "subset", "stratifier", "stratum", "metric",
        "n", "paired_mean", "ci_lo", "ci_hi", "frac_pos", "sign_p"])
    write_csv(out_dir / "paired_by_benchmark.csv", bench_rows, [
        "dataset", "pair", "subset", "benchmark", "metric", "n",
        "paired_mean", "ci_lo", "ci_hi", "frac_pos", "sign_p"])
    anc_fields = [
        "dataset", "pair", "subset", "metric", "model", "n", "intercept",
        "beta_total_kl", "beta_rkl_base", "beta_fkl_base",
        "se_intercept", "se_total_kl", "se_rkl_base", "se_fkl_base",
        "p_intercept", "p_total_kl", "p_rkl_base", "p_fkl_base", "r2"]
    write_csv(out_dir / "ancova.csv", anc_rows, anc_fields)

    for pair_label, tab in per_position_tables.items():
        np.savez_compressed(out_dir / f"heldout_per_position_{pair_label}.npz",
                            **tab)

    # ------------------------------------------------------------------
    # summary.json (full records)
    # ------------------------------------------------------------------
    summary = {
        "config": str(args.config),
        "datasets": [g["name"] for g in grids],
        "pairs": pairs,
        "overall": rows,
        "by_eval_quadrant": quad_rows,
        "by_base_kl_quintile": kl_rows,
        "by_benchmark": bench_rows,
        "ancova": anc_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------------
    # markdown report
    # ------------------------------------------------------------------
    L = []
    A = L.append
    A("# joint4 paired 分析：同一批位置上 RKL vs FKL\n")
    A("数据：`%s` 的 pool / heldout / teacher 逐位置 KL。\n"
      % Path(args.heldout_npz).parent)
    A("配对定义：同一评估位置上，`dKL_arm = KL_base - KL_arm`；"
      "`cRKL = dRKL_RKLarm - dRKL_FKLarm`（>0 表示 RKL 臂把 RKL 降得更多），"
      "`cFKL = dFKL_RKLarm - dFKL_FKLarm`（<0 表示 FKL 臂把 FKL 降得更多）。"
      "CI 为正态近似 95%，`sign_p` 为符号检验（双侧）。\n")
    A("口径：heldout / teacher 的象限用 full-vocab 熵；pool 的象限用 "
      "top-60 union 熵（与训练 mask 同源），in-sample 行直接使用训练 flag。\n")

    # main table: heldout target quadrant + insample + teacher target_quad
    A("## 1. 主结果\n")
    A("| dataset | pair | subset | metric | n | base | KL(RKL臂) | KL(FKL臂) | "
      "red(RKL臂) | red(FKL臂) | 配对差 [95% CI] | sign_p |")
    A("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in rows:
        if r["dataset"] == "pool" and r["subset"] != "insample":
            continue
        if r["dataset"] in ("heldout", "teacher") and r["subset"] != "target_quad":
            continue
        A(f"| {r['dataset']} | {r['pair']} | {r['subset']} | {r['metric']} | "
          f"{r['n']} | {fmt(r['base_mean'])} | "
          f"{fmt(r['arm_rkl_mean'])} | {fmt(r['arm_fkl_mean'])} | "
          f"{fmt(r['red_rkl']*100,1)}% | {fmt(r['red_fkl']*100,1)}% | "
          f"{fmt(r['paired_mean'],5)} [{fmt(r['ci_lo'],5)},"
          f"{fmt(r['ci_hi'],5)}] | {fmt(r['sign_p'],3)} |")
    A("")
    A("注：`ΔRKL臂`/`ΔFKL臂` 是各自 loss 对应 KL 的相对降幅（对该行 base 均值）。"
      "配对差的符号含义见上。\n")

    # automatic reading of the direction hypothesis
    A("### 自动判读（方向匹配）\n")
    for p in pairs:
        q = p["quadrant"]
        def get(dataset, subset, metric, field):
            for r in rows:
                if (r["dataset"] == dataset and r["pair"] == p["pair"]
                        and r["subset"] == subset and r["metric"] == metric):
                    return r[field]
            return None
        cr = get("heldout", "target_quad", "rkl", "paired_mean")
        cf = get("heldout", "target_quad", "fkl", "paired_mean")
        cr_lo = get("heldout", "target_quad", "rkl", "ci_lo")
        cr_hi = get("heldout", "target_quad", "rkl", "ci_hi")
        cf_lo = get("heldout", "target_quad", "fkl", "ci_lo")
        cf_hi = get("heldout", "target_quad", "fkl", "ci_hi")
        tr = get("teacher", "target_quad", "rkl", "paired_mean")
        tf = get("teacher", "target_quad", "fkl", "paired_mean")
        if cr is None:
            continue
        sig_r = cr_lo is not None and (cr_lo > 0 or cr_hi < 0)
        sig_f = cf_lo is not None and (cf_lo > 0 or cf_hi < 0)
        if q == "HL":
            ok = (cr > 0) and (cf < 0)
            A(f"- **{p['pair']}（HL）**：heldout 同象限 cRKL={fmt(cr,5)} "
              f"[{fmt(cr_lo,5)},{fmt(cr_hi,5)}]（RKL 臂优势"
              f"{'显著' if sig_r else '不显著'}），cFKL={fmt(cf,5)} "
              f"[{fmt(cf_lo,5)},{fmt(cf_hi,5)}]（FKL 臂优势"
              f"{'显著' if sig_f else '不显著'}）；teacher 同象限 "
              f"cRKL={fmt(tr,5)}、cFKL={fmt(tf,5)}。"
              f" -> 方向{'吻合' if ok else '不吻合/部分吻合'}于 HL→RKL。")
        elif q == "LH":
            ok = (cf < 0) and (cr > 0)
            A(f"- **{p['pair']}（LH）**：heldout 同象限 cFKL={fmt(cf,5)} "
              f"[{fmt(cf_lo,5)},{fmt(cf_hi,5)}]（FKL 臂优势"
              f"{'显著' if sig_f else '不显著'}），cRKL={fmt(cr,5)} "
              f"[{fmt(cr_lo,5)},{fmt(cr_hi,5)}]（RKL 臂优势"
              f"{'显著' if sig_r else '不显著'}）；teacher 同象限 "
              f"cFKL={fmt(tf,5)}、cRKL={fmt(tr,5)}。"
              f" -> 方向{'吻合' if ok else '不吻合/部分吻合'}于 LH→FKL。")
        else:
            A(f"- **{p['pair']}（{q}）**：heldout cRKL={fmt(cr,5)}、"
              f"cFKL={fmt(cf,5)}；teacher cRKL={fmt(tr,5)}、cFKL={fmt(tf,5)}。")
    A("")

    # quintile table
    A("## 2. 按 base KL 五分位（目标象限）\n")
    A("| dataset | pair | stratifier | stratum | metric | n | 配对差 [95% CI] | sign_p |")
    A("|---|---|---|---|---|---:|---|---:|")
    for r in kl_rows:
        if r["subset"] not in ("target_quad", "insample"):
            continue
        A(f"| {r['dataset']} | {r['pair']} | {r['stratifier']} | "
          f"{r['stratum']} | {r['metric']} | {r['n']} | "
          f"{fmt(r['paired_mean'],5)} [{fmt(r['ci_lo'],5)},"
          f"{fmt(r['ci_hi'],5)}] | {fmt(r['sign_p'],3)} |")
    A("")

    # eval quadrant table
    A("## 3. 按评估位置象限\n")
    A("| dataset | pair | eval quadrant | metric | n | 配对差 [95% CI] | sign_p |")
    A("|---|---|---|---|---:|---|---:|")
    for r in quad_rows:
        A(f"| {r['dataset']} | {r['pair']} | {r['eval_quadrant']} | "
          f"{r['metric']} | {r['n']} | {fmt(r['paired_mean'],5)} "
          f"[{fmt(r['ci_lo'],5)},{fmt(r['ci_hi'],5)}] | {fmt(r['sign_p'],3)} |")
    A("")

    # ANCOVA
    A("## 4. ANCOVA（协变量 base RKL / FKL 或 total）\n")
    A("回归 `c = α + β·covariates`；HC1 稳健标准误。`cov_rkl_fkl` 同时控制 "
      "base RKL 与 FKL，`cov_total` 只控制 total KL。\n")
    A("| dataset | pair | subset | metric | model | n | α | β_total | β_RKL | β_FKL | R² |")
    A("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in anc_rows:
        if r["subset"] not in ("target_quad", "insample"):
            continue
        A(f"| {r['dataset']} | {r['pair']} | {r['subset']} | {r['metric']} | "
          f"{r['model']} | {r['n']} | {fmt(r['intercept'],5)} | "
          f"{fmt(r['beta_total_kl'],5)} | {fmt(r['beta_rkl_base'],5)} | "
          f"{fmt(r['beta_fkl_base'],5)} | {fmt(r['r2'],3)} |")
    A("")

    # benchmark table
    if bench_rows:
        A("## 5. Teacher benchmark\n")
        A("| pair | subset | benchmark | metric | n | 配对差 [95% CI] | sign_p |")
        A("|---|---|---|---|---:|---|---:|")
        for r in bench_rows:
            A(f"| {r['pair']} | {r['subset']} | {r['benchmark']} | "
              f"{r['metric']} | {r['n']} | {fmt(r['paired_mean'],5)} "
              f"[{fmt(r['ci_lo'],5)},{fmt(r['ci_hi'],5)}] | "
              f"{fmt(r['sign_p'],3)} |")
        A("")

    A("## 6. 方法与判读注意\n")
    A("- 本分析使用同一批评估位置上的逐位置 KL，配对差直接消掉位置难度；"
      "CI 用逐位置差的正态近似（n 很大）。")
    A("- `pool_insample` 是训练位置（in-sample），`heldout` 与 `teacher` 是"
      "未参与训练的位置/轨迹；方向结论以 heldout/teacher 为准。")
    A("- base KL 五分组是在目标象限内部计算的；组内仍有位置异质性，"
      "ANCOVA 进一步控制 base RKL/FKL。")
    A("- 配对差只说明两个 arm 在同一位置的相对 KL 变化，不能单独当作能力指标；"
      "能力结论仍要结合 11-28 的 teacher/pool 评测与方向匹配框架。")
    A("")
    A("产物：`paired_overall.csv`、`paired_by_eval_quadrant.csv`、"
      "`paired_by_base_kl_quintile.csv`、`paired_by_benchmark.csv`、"
      "`ancova.csv`、`heldout_per_position_<pair>.npz`、`summary.json`。")
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")

    print(f"[joint4-paired] wrote {out_dir}/REPORT_zh.md "
          f"({len(rows)} overall rows, {len(anc_rows)} ANCOVA rows)")


if __name__ == "__main__":
    main()
