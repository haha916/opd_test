#!/usr/bin/env python
"""Which coverage direction predicts teacher-top1 repair under full RKL?

Compares, on the 64-trajectory full-RKL run (step 1 -> step 500):

  student -> teacher   s0 = p_S(teacher top1)
                       m0 = sum_{v: p_T>1%} p_S(v)          (set mass)
                       cov0 = |S n T| / |T|                 (set coverage)
  teacher -> student   t0 = p_T(student top1)
                       mT0 = sum_{v: p_S>1%} p_T(v)
                       prec0 = |S n T| / |S|
  symmetric            J0 = |S n T| / |S u T|
  teacher confidence   qT = p_T(teacher top1)

Outcomes at step 500:
  * cross: among positions not already at half the teacher confidence
    (s0 < 0.5 qT), did p_S(teacher top1) reach 0.5 qT?
  * gain: did p_S(teacher top1) rise by >= 0.05 (and >= 0.1)?

Reports AUC (rank-based; ties broken arbitrarily) with bootstrap CIs for the
cross outcome.  Positions are restricted to base RKL >= 0.1 and s0 <= 0.8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "outputs/long_run_20261112/rkl"
OUT_DIR = REPO_ROOT / "outputs/long_run_20261112/coverage_predictor_comparison"


def rank_ord(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1)
    return r


def auc(y, x):
    y = np.asarray(y, bool)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rank_ord(x)
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def load_union(path):
    z = np.load(path)
    ids = z["u_ids"].astype(np.int32)
    valid = ids >= 0
    sp = z["u_s_logp"].astype(np.float32)
    tp = z["u_t_logp"].astype(np.float32)
    ps = np.exp(sp) * valid
    pt = np.exp(tp) * valid
    rkl = (ps * (sp - tp)).sum(1)
    return z, ids, valid, ps, pt, rkl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(RUN_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--min-rkl", type=float, default=0.1)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    z0, ids0, v0, ps0, pt0, r0 = load_union(Path(args.run_dir) / "step_0001.npz")
    n = len(ids0)
    rows = np.arange(n)
    base_off = np.zeros(64, dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z0["traj_indices"], z0["lengths"])):
        base_off[int(pi)] = int(z0["offsets"][j])

    s_idx = ps0.argmax(1)
    t_idx = pt0.argmax(1)
    t1 = ids0[rows, t_idx]
    s0 = ps0[rows, t_idx]
    q_t = pt0[rows, t_idx]
    t0 = pt0[rows, s_idx]

    S = (ps0 > 0.01) & v0
    T = (pt0 > 0.01) & v0
    n_s = S.sum(1)
    n_t = T.sum(1)
    inter = (S & T).sum(1)
    union = n_s + n_t - inter
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    cov = inter / np.maximum(n_t, 1)
    prec = inter / np.maximum(n_s, 1)
    m0 = (ps0 * T).sum(1)
    m_t0 = (pt0 * S).sum(1)

    z5, ids5, v5, ps5, pt5, _ = load_union(Path(args.run_dir) / "step_0500.npz")
    ids5c = np.empty_like(ids5)
    ps5c = np.empty_like(ps5)
    for j, (pi, rr) in enumerate(zip(z5["traj_indices"], z5["lengths"])):
        a = int(z5["offsets"][j])
        c = base_off[int(pi)]
        ids5c[c:c + int(rr)] = ids5[a:a + int(rr)]
        ps5c[c:c + int(rr)] = ps5[a:a + int(rr)]
    v5c = ids5c >= 0
    hit = (ids5c == t1[:, None]) & v5c
    present = hit.any(1)
    idx = hit.argmax(1)
    s5 = np.where(present, ps5c[rows, idx], np.nan)

    metrics = {
        "s0": s0, "m0": m0, "cov0": cov, "t0": t0,
        "mT0": m_t0, "J0": jac, "prec0": prec, "qT": q_t,
    }
    not_fixed = (r0 >= args.min_rkl) & (s0 <= 0.8)
    cross = not_fixed & (s0 < 0.5 * q_t)
    y_cross = s5 >= 0.5 * q_t
    y_gain05 = (s5 - s0) >= 0.05
    y_gain10 = (s5 - s0) >= 0.1

    def table(mask, y):
        return {name: float(auc(y[mask], x[mask])) for name, x in metrics.items()}

    results = {
        "setup": {
            "n_positions": int(n),
            "min_rkl": args.min_rkl,
            "not_fixed_n": int(not_fixed.sum()),
            "cross_n": int(cross.sum()),
            "cross_positive_rate": float(y_cross[cross].mean()),
            "gain05_n": int(not_fixed.sum()),
            "gain05_positive_rate": float(y_gain05[not_fixed].mean()),
        },
        "auc_cross_half_teacher_confidence": table(cross, y_cross),
        "auc_gain_ge_0.05": table(not_fixed, y_gain05),
        "auc_gain_ge_0.10": table(not_fixed, y_gain10),
    }

    # Bootstrap CIs for the cross outcome.
    rng = np.random.default_rng(0)
    idxs = cross.nonzero()[0]
    yy = y_cross[cross]
    B = 200
    names = list(metrics)
    boot = {k: [] for k in names}
    diff_keys = [("s0", "t0"), ("s0", "J0"), ("s0", "m0"), ("t0", "J0")]
    diffs = {f"{a}-{b}": [] for a, b in diff_keys}
    for _ in range(B):
        take = rng.choice(idxs, size=len(idxs), replace=True)
        yb = y_cross[take]
        ab = {k: metrics[k][take] for k in names}
        for k in names:
            boot[k].append(auc(yb, ab[k]))
        for a, b in diff_keys:
            diffs[f"{a}-{b}"].append(auc(yb, ab[a]) - auc(yb, ab[b]))
    results["bootstrap_cross"] = {
        "B": B,
        "auc_ci": {
            k: {
                "mean": float(np.mean(v)),
                "lo": float(np.quantile(v, 0.025)),
                "hi": float(np.quantile(v, 0.975)),
            } for k, v in boot.items()
        },
        "diff_ci": {
            k: {
                "mean": float(np.mean(v)),
                "lo": float(np.quantile(v, 0.025)),
                "hi": float(np.quantile(v, 0.975)),
            } for k, v in diffs.items()
        },
    }

    with open(out / "analysis.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# 修复预测：学生→教师的覆盖 vs 教师→学生的覆盖 vs 对称 support overlap\n\n",
        "数据：`outputs/long_run_20261112/rkl`（full-RKL 500 步，64 轨迹，86,803 位置）。",
        f"样本：base RKL≥{args.min_rkl:g} 且 s0≤0.8（{int(not_fixed.sum())} 个位置）。",
        "s0=学生给教师 top1 的概率；m0=学生对教师 1% 集合的质量覆盖；",
        "cov0=|S∩T|/|T|；t0=教师给学生 top1 的概率；mT0=教师在学生 1% 集合上的质量；",
        "J0=1% support Jaccard；qT=教师 top1 置信度。\n\n",
        "## 结果 A：base 未到教师一半置信度的位置，500 步后是否跨过 0.5 qT\n",
        f"n={int(cross.sum())}，正例率={y_cross[cross].mean():.3f}\n\n",
        "| 指标 | AUC | 95% CI |\n|---|---:|---:|\n",
    ]
    for k in ["s0", "cov0", "t0", "mT0", "J0", "m0", "prec0", "qT"]:
        b = results["bootstrap_cross"]["auc_ci"][k]
        lines.append(f"| {k} | {b['mean']:.3f} | [{b['lo']:.3f},{b['hi']:.3f}] |\n")
    lines.append("\n## 结果 B：绝对增益 Δs≥0.05 / ≥0.10\n\n")
    lines.append("| 指标 | AUC(Δs≥0.05) | AUC(Δs≥0.10) |\n|---|---:|---:|\n")
    for k in ["s0", "cov0", "t0", "mT0", "J0", "m0", "prec0", "qT"]:
        lines.append(
            f"| {k} | {results['auc_gain_ge_0.05'][k]:.3f} | "
            f"{results['auc_gain_ge_0.10'][k]:.3f} |\n")
    lines.append("\n## AUC 差（bootstrap，cross 结果）\n\n")
    lines.append("| 差值 | 均值 | 95% CI |\n|---|---:|---:|\n")
    for k, v in results["bootstrap_cross"]["diff_ci"].items():
        lines.append(f"| {k} | {v['mean']:+.3f} | [{v['lo']:+.3f},{v['hi']:+.3f}] |\n")
    (out / "REPORT_zh.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
