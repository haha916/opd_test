#!/usr/bin/env python
"""Sequence-level view of the full-RKL 500-step run.

Instead of pooling all positions, treat each of the 64 fixed trajectories as a
unit:

  * KL sum / mean at step 1 and step 500, and the relative KL drop;
  * per-sequence KL trajectory over the 64 recorded steps;
  * base coverage metrics aggregated per sequence (mean and KL-weighted):
    s0 = p_S(teacher top1), m0 = student mass on teacher 1% set,
    cov0, t0 = p_T(student top1), J0, qT, and the repairable-gate fraction;
  * cross-sequence Spearman: does a sequence with more student->teacher
    coverage at base lose more KL?
  * within-sequence Spearman: inside each sequence, does a position with
    larger s0 lose more KL?
  * within-sequence attribution: share of each sequence's KL reduction that
    comes from s0 bins (median across sequences).

Writes ``analysis.json`` and ``REPORT_zh.md``.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "outputs/long_run_20261112/rkl"
OUT_DIR = REPO_ROOT / "outputs/long_run_20261112/sequence_kl_drop"
GATE_QS = 0.5
GATE_S_LO = 0.01
GATE_S_HI = 0.5
GATE_R_MIN = 0.1


def rank_ord(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1)
    return r


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rank_ord(x), rank_ord(y))[0, 1])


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
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(Path(args.run_dir) / "step_*.npz")))
    steps = [int(Path(f).stem.split("_")[1]) for f in files]
    n_steps = len(files)

    z0, ids0, v0, ps0, pt0, r0 = load_union(files[0])
    n = len(ids0)
    rows = np.arange(n)
    base_off = np.zeros(64, dtype=np.int64)
    base_len = np.zeros(64, dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z0["traj_indices"], z0["lengths"])):
        base_off[int(pi)] = int(z0["offsets"][j])
        base_len[int(pi)] = int(rr)
    starts = base_off.copy()
    ends = base_off + base_len
    seq_n = base_len.astype(np.int64)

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
    mass0 = (ps0 * T).sum(1)
    pause = (pt0 * S).sum(1)
    gate = (q_t >= GATE_QS) & (s0 >= GATE_S_LO) & (s0 <= GATE_S_HI) & (r0 >= GATE_R_MIN)

    metrics = {
        "s0": s0, "mass0": mass0, "cov0": cov, "t0": t0,
        "teacher_mass_on_student_support": pause, "J0": jac, "qT": q_t,
        "gate": gate.astype(float),
    }

    # Per-step per-sequence KL sums.
    kl_sum = np.zeros((n_steps, 64), dtype=np.float64)
    kl_mean = np.zeros((n_steps, 64), dtype=np.float64)
    for k, f in enumerate(files):
        z, ids, valid, ps, pt, rkl = load_union(f)
        idc = np.empty_like(ids)
        rc = np.empty_like(rkl)
        for j, (pi, rr) in enumerate(zip(z["traj_indices"], z["lengths"])):
            a = int(z["offsets"][j])
            c = base_off[int(pi)]
            idc[c:c + int(rr)] = ids[a:a + int(rr)]
            rc[c:c + int(rr)] = rkl[a:a + int(rr)]
        for pi in range(64):
            a, b = int(starts[pi]), int(ends[pi])
            kl_sum[k, pi] = rc[a:b].sum()
            kl_mean[k, pi] = rc[a:b].mean()

    r0_seq = kl_sum[0]
    r500_seq = kl_sum[-1]
    rel_drop = 1 - r500_seq / np.maximum(r0_seq, 1e-12)

    # Per-sequence base coverage aggregates (unweighted and KL-weighted).
    seq_stats = {}
    for name, arr in metrics.items():
        mean = np.empty(64)
        wmean = np.empty(64)
        for pi in range(64):
            a, b = int(starts[pi]), int(ends[pi])
            x = arr[a:b]
            w = r0[a:b]
            mean[pi] = x.mean()
            wmean[pi] = (x * w).sum() / max(w.sum(), 1e-12)
        seq_stats[name] = {"mean": mean, "rkl_weighted": wmean}

    # Cross-sequence correlations with relative and absolute KL drop.
    abs_drop = r0_seq - r500_seq
    corr = {}
    corr_abs = {}
    for name in metrics:
        corr[name] = {
            "spearman_drop_vs_mean": spearman(seq_stats[name]["mean"], rel_drop),
            "spearman_drop_vs_rklweighted": spearman(
                seq_stats[name]["rkl_weighted"], rel_drop),
        }
        corr_abs[name] = {
            "spearman_drop_vs_mean": spearman(seq_stats[name]["mean"], abs_drop),
            "spearman_drop_vs_rklweighted": spearman(
                seq_stats[name]["rkl_weighted"], abs_drop),
        }
    # Also correlate base KL level and sequence length for context.
    corr["base_kl_sum"] = {
        "spearman_drop_vs_mean": spearman(r0_seq, rel_drop),
        "spearman_drop_vs_rklweighted": float("nan"),
    }
    corr["seq_len"] = {
        "spearman_drop_vs_mean": spearman(seq_n, rel_drop),
        "spearman_drop_vs_rklweighted": float("nan"),
    }
    corr_abs["base_kl_sum"] = {
        "spearman_drop_vs_mean": spearman(r0_seq, abs_drop),
        "spearman_drop_vs_rklweighted": float("nan"),
    }
    corr_abs["seq_len"] = {
        "spearman_drop_vs_mean": spearman(seq_n, abs_drop),
        "spearman_drop_vs_rklweighted": float("nan"),
    }

    # Within-sequence Spearman(s0, dRKL) on positions with base RKL >= 0.1.
    # per-position RKL at step 500 (reuse last file)
    z5, ids5, v5, ps5, pt5, r5 = load_union(files[-1])
    r5c = np.empty_like(r5)
    for j, (pi, rr) in enumerate(zip(z5["traj_indices"], z5["lengths"])):
        a = int(z5["offsets"][j])
        c = base_off[int(pi)]
        r5c[c:c + int(rr)] = r5[a:a + int(rr)]
    dr = r0 - r5c
    rel_pos = np.where(r0 >= 0.1, 1 - r5c / np.maximum(r0, 1e-12), np.nan)
    within = []
    within_rel = []
    for pi in range(64):
        a, b = int(starts[pi]), int(ends[pi])
        m = r0[a:b] >= 0.1
        if m.sum() < 20:
            continue
        within.append(spearman(s0[a:b][m], dr[a:b][m]))
        within_rel.append(spearman(s0[a:b][m], rel_pos[a:b][m]))
    within = np.asarray(within)
    within_rel = np.asarray(within_rel)

    # Within-sequence attribution by s0 bins: share of each sequence's KL
    # reduction that comes from the bin (median across sequences).
    bins = [(0.0, 0.001), (0.001, 0.01), (0.01, 0.05),
            (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
    attr = {}
    for lo, hi in bins:
        share = []
        base_share = []
        rel_drop_bin = []
        for pi in range(64):
            a, b = int(starts[pi]), int(ends[pi])
            m = (s0[a:b] >= lo) & (s0[a:b] < hi)
            share.append(dr[a:b][m].sum() / max(dr[a:b].sum(), 1e-12))
            base_share.append(r0[a:b][m].sum() / max(r0[a:b].sum(), 1e-12))
            mm = m & (r0[a:b] >= 0.1)
            if mm.sum():
                rel_drop_bin.append(
                    np.median(1 - r5c[a:b][mm] / np.maximum(r0[a:b][mm], 1e-12)))
        attr[f"s0[{lo},{hi})"] = {
            "n_positions": int(sum(((s0[int(starts[p]):int(ends[p])] >= lo) &
                                    (s0[int(starts[p]):int(ends[p])] < hi)).sum()
                                   for p in range(64))),
            "median_share_of_sequence_kl_drop": float(np.median(share)),
            "mean_share_of_sequence_kl_drop": float(np.mean(share)),
            "median_share_of_sequence_base_kl": float(np.median(base_share)),
            "median_relative_drop_in_bin": float(np.median(rel_drop_bin))
            if rel_drop_bin else float("nan"),
        }

    analysis = {
        "run_dir": str(Path(args.run_dir).resolve()),
        "n_sequences": 64,
        "steps": steps,
        "overall": {
            "kl_sum_base": float(r0_seq.sum()),
            "kl_sum_500": float(r500_seq.sum()),
            "relative_drop": float(1 - r500_seq.sum() / r0_seq.sum()),
            "seq_drop_median": float(np.median(rel_drop)),
            "seq_drop_q25": float(np.quantile(rel_drop, 0.25)),
            "seq_drop_q75": float(np.quantile(rel_drop, 0.75)),
        },
        "cross_sequence_spearman": corr,
        "cross_sequence_spearman_absolute_drop": corr_abs,
        "within_sequence_spearman_s0_vs_dRKL": {
            "n_sequences": int(len(within)),
            "median": float(np.median(within)),
            "q25": float(np.quantile(within, 0.25)),
            "q75": float(np.quantile(within, 0.75)),
            "positive_fraction": float((within > 0).mean()),
        },
        "within_sequence_spearman_s0_vs_relative_KL_drop": {
            "n_sequences": int(len(within_rel)),
            "median": float(np.median(within_rel)),
            "q25": float(np.quantile(within_rel, 0.25)),
            "q75": float(np.quantile(within_rel, 0.75)),
            "positive_fraction": float((within_rel > 0).mean()),
        },
        "within_sequence_attribution": attr,
        "per_sequence": {
            "base_kl_sum": r0_seq.tolist(),
            "kl_sum_500": r500_seq.tolist(),
            "absolute_drop": abs_drop.tolist(),
            "relative_drop": rel_drop.tolist(),
            "seq_len": seq_n.tolist(),
            "mean_s0": seq_stats["s0"]["mean"].tolist(),
            "rklweighted_s0": seq_stats["s0"]["rkl_weighted"].tolist(),
            "gate_fraction": seq_stats["gate"]["mean"].tolist(),
            "gate_rkl_share": seq_stats["gate"]["rkl_weighted"].tolist(),
            "seq_stats_mean": {
                k: v["mean"].tolist() for k, v in seq_stats.items()},
            "seq_stats_rkl_weighted": {
                k: v["rkl_weighted"].tolist() for k, v in seq_stats.items()},
        },
    }
    with open(out / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    lines = [
        "# 按序列看 full-RKL 500 步的 KL 降幅\n\n",
        f"数据：`{Path(args.run_dir).resolve()}`，64 条固定轨迹，",
        f"step 1 → step 500。全池 KL sum {analysis['overall']['kl_sum_base']:.1f}"
        f" → {analysis['overall']['kl_sum_500']:.1f}，"
        f"相对降幅 {analysis['overall']['relative_drop']:.1%}。\n",
        f"序列级相对降幅：中位 {analysis['overall']['seq_drop_median']:.1%}，",
        f"IQR [{analysis['overall']['seq_drop_q25']:.1%},"
        f"{analysis['overall']['seq_drop_q75']:.1%}]。\n\n",
        "## 序列间：base 覆盖度与序列 KL 降幅的 Spearman\n\n",
        "| 指标 | vs 未加权均值 | vs RKL 加权 |\n|---|---:|---:|\n",
    ]
    for name in ["s0", "mass0", "cov0", "t0",
                 "teacher_mass_on_student_support", "J0", "qT", "gate",
                 "base_kl_sum", "seq_len"]:
        c = corr[name]
        w = ("—" if np.isnan(c["spearman_drop_vs_rklweighted"])
             else f"{c['spearman_drop_vs_rklweighted']:+.3f}")
        lines.append(
            f"| {name} | {c['spearman_drop_vs_mean']:+.3f} | {w} |\n")
    lines.append("\n## 序列间：同一批指标与**绝对** KL 降幅的 Spearman\n\n")
    lines.append("| 指标 | vs 未加权均值 | vs RKL 加权 |\n|---|---:|---:|\n")
    for name in ["s0", "mass0", "cov0", "t0",
                 "teacher_mass_on_student_support", "J0", "qT", "gate",
                 "base_kl_sum", "seq_len"]:
        c = corr_abs[name]
        w = ("—" if np.isnan(c["spearman_drop_vs_rklweighted"])
             else f"{c['spearman_drop_vs_rklweighted']:+.3f}")
        lines.append(
            f"| {name} | {c['spearman_drop_vs_mean']:+.3f} | {w} |\n")
    w = analysis["within_sequence_spearman_s0_vs_dRKL"]
    wr = analysis["within_sequence_spearman_s0_vs_relative_KL_drop"]
    lines.append(
        "\n## 序列内：s0 与逐位置 KL 变化的 Spearman\n\n"
        f"绝对 ΔRKL：{w['n_sequences']} 条序列，中位 {w['median']:+.3f}，"
        f"IQR [{w['q25']:+.3f},{w['q75']:+.3f}]，"
        f"正相关序列占 {w['positive_fraction']:.1%}。\n\n"
        f"相对降幅 1−RKL500/RKL1（仅 base RKL≥0.1）："
        f"{wr['n_sequences']} 条序列，中位 {wr['median']:+.3f}，"
        f"IQR [{wr['q25']:+.3f},{wr['q75']:+.3f}]，"
        f"正相关序列占 {wr['positive_fraction']:.1%}。\n\n")
    lines.append("## 序列内归因：s0 分箱对序列 KL 降幅的贡献\n\n")
    lines.append("| s0 分箱 | 位置数 | 占序列 KL 降幅（中位） | 占序列 base KL（中位） | 箱内相对降幅（中位） |\n")
    lines.append("|---|---:|---:|---:|---:|\n")
    for k, v in attr.items():
        lines.append(
            f"| {k} | {v['n_positions']} | "
            f"{v['median_share_of_sequence_kl_drop']:.1%} | "
            f"{v['median_share_of_sequence_base_kl']:.1%} | "
            f"{v['median_relative_drop_in_bin']:.1%} |\n")
    (out / "REPORT_zh.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
