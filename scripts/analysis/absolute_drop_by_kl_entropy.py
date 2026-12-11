#!/usr/bin/env python
"""Absolute KL drop inside a sequence, split by base KL and entropy.

For every position of the 64 fixed trajectories (full-RKL run, step 1 ->
step 500) compute

    R0  = RKL at base              R5 = RKL at step 500
    dR  = R0 - R5                  rel = 1 - R5/R0   (R0 > 0)
    H_S = student entropy at base  H_T = teacher entropy at base

and tabulate dR / rel by bins of R0 and H_S (and H_T).  Besides the pooled
table, each cell is also aggregated *within each sequence* first (per-sequence
median dR, per-sequence share of that sequence's total dR), then summarized
across the 64 sequences, so one long sequence cannot dominate.

Writes ``analysis.json`` and ``REPORT_zh.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "outputs/long_run_20261112/rkl"
OUT_DIR = REPO_ROOT / "outputs/long_run_20261112/absolute_drop_kl_entropy"
KL_BINS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, np.inf]
H_BINS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, np.inf]
KL_BINS_2D = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, np.inf]
H_BINS_2D = [0.0, 0.05, 0.2, 0.6, 1.2, 2.5, np.inf]


def load_union(path):
    z = np.load(path)
    ids = z["u_ids"].astype(np.int32)
    valid = ids >= 0
    sp = z["u_s_logp"].astype(np.float32)
    tp = z["u_t_logp"].astype(np.float32)
    ps = np.exp(sp) * valid
    pt = np.exp(tp) * valid
    rkl = (ps * (sp - tp)).sum(1)
    h_s = -(ps * np.log(np.maximum(ps, 1e-12))).sum(1)
    h_t = -(pt * np.log(np.maximum(pt, 1e-12))).sum(1)
    return z, ids, valid, ps, pt, rkl, h_s, h_t


def bin_label(lo, hi):
    right = "inf" if np.isinf(hi) else f"{hi:g}"
    return f"[{lo:g},{right})"


def cell_stats(mask, r0, dr, rel, hs, ht, seq_id, seq_tot_dr):
    if mask.sum() == 0:
        return None
    seqs = np.unique(seq_id[mask])
    per_seq_med = []
    per_seq_share = []
    for s in seqs:
        m = mask & (seq_id == s)
        if m.sum() < 3:
            continue
        per_seq_med.append(float(np.median(dr[m])))
        per_seq_share.append(float(dr[m].sum() / max(seq_tot_dr[s], 1e-12)))
    valid_rel = mask & (r0 > 0)
    return {
        "n": int(mask.sum()),
        "n_sequences": int(len(seqs)),
        "median_r0": float(np.median(r0[mask])),
        "mean_r0": float(r0[mask].mean()),
        "median_dr": float(np.median(dr[mask])),
        "mean_dr": float(dr[mask].mean()),
        "median_rel": float(np.median(rel[valid_rel]))
        if valid_rel.any() else float("nan"),
        "median_h_s": float(np.median(hs[mask])),
        "median_h_t": float(np.median(ht[mask])),
        "share_positions": float(mask.mean()),
        "share_total_dr": float(dr[mask].sum() / max(dr.sum(), 1e-12)),
        "within_seq": {
            "n_sequences": int(len(per_seq_med)),
            "median_of_seq_median_dr": float(np.median(per_seq_med))
            if per_seq_med else float("nan"),
            "median_of_seq_share_dr": float(np.median(per_seq_share))
            if per_seq_share else float("nan"),
        },
    }


def table_1d(r0, dr, rel, hs, ht, seq_id, seq_tot_dr, edges, key):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (key >= lo) & (key < hi)
        out[bin_label(lo, hi)] = cell_stats(
            m, r0, dr, rel, hs, ht, seq_id, seq_tot_dr)
    return out


def table_2d(r0, dr, rel, hs, ht, seq_id, seq_tot_dr,
             x_edges, y_edges, x, y):
    out = {}
    for xlo, xhi in zip(x_edges[:-1], x_edges[1:]):
        for ylo, yhi in zip(y_edges[:-1], y_edges[1:]):
            m = (x >= xlo) & (x < xhi) & (y >= ylo) & (y < yhi)
            s = cell_stats(m, r0, dr, rel, hs, ht, seq_id, seq_tot_dr)
            out[f"{bin_label(xlo, xhi)}x{bin_label(ylo, yhi)}"] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(RUN_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    z0, ids0, v0, ps0, pt0, r0, hs0, ht0 = load_union(
        Path(args.run_dir) / "step_0001.npz")
    n = len(r0)
    base_off = np.zeros(64, dtype=np.int64)
    base_len = np.zeros(64, dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z0["traj_indices"], z0["lengths"])):
        base_off[int(pi)] = int(z0["offsets"][j])
        base_len[int(pi)] = int(rr)
    seq_id = np.empty(n, dtype=np.int32)
    for pi in range(64):
        seq_id[base_off[pi]:base_off[pi] + base_len[pi]] = pi

    z5, ids5, v5, ps5, pt5, r5, hs5, ht5 = load_union(
        Path(args.run_dir) / "step_0500.npz")
    r5c = np.empty_like(r5)
    for j, (pi, rr) in enumerate(zip(z5["traj_indices"], z5["lengths"])):
        a = int(z5["offsets"][j])
        c = base_off[int(pi)]
        r5c[c:c + int(rr)] = r5[a:a + int(rr)]
    dr = r0 - r5c
    rel = np.where(r0 > 0, 1 - r5c / np.maximum(r0, 1e-12), np.nan)
    seq_tot_dr = np.zeros(64, dtype=np.float64)
    for pi in range(64):
        a, b = base_off[pi], base_off[pi] + base_len[pi]
        seq_tot_dr[pi] = dr[a:b].sum()

    analysis = {
        "run_dir": str(Path(args.run_dir).resolve()),
        "overall": {
            "n": int(n),
            "base_kl_sum": float(r0.sum()),
            "kl_sum_500": float(r5c.sum()),
            "absolute_drop": float(dr.sum()),
            "relative_drop": float(1 - r5c.sum() / r0.sum()),
            "median_h_s": float(np.median(hs0)),
            "median_h_t": float(np.median(ht0)),
        },
        "marginal_base_kl": table_1d(
            r0, dr, rel, hs0, ht0, seq_id, seq_tot_dr, KL_BINS, r0),
        "marginal_h_s": table_1d(
            r0, dr, rel, hs0, ht0, seq_id, seq_tot_dr, H_BINS, hs0),
        "marginal_h_t": table_1d(
            r0, dr, rel, hs0, ht0, seq_id, seq_tot_dr, H_BINS, ht0),
        "kl_x_h_s": table_2d(
            r0, dr, rel, hs0, ht0, seq_id, seq_tot_dr,
            KL_BINS_2D, H_BINS_2D, r0, hs0),
        "kl_x_h_t": table_2d(
            r0, dr, rel, hs0, ht0, seq_id, seq_tot_dr,
            KL_BINS_2D, H_BINS_2D, r0, ht0),
    }
    with open(out / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    def row(label, c):
        if c is None:
            return f"| {label} | 0 | — | — | — | — | — | — |\n"
        return (
            f"| {label} | {c['n']} | {c['share_positions']:.1%} | "
            f"{c['median_r0']:.3f} | {c['median_dr']:.3f} | "
            f"{c['median_rel']:.1%} | {c['share_total_dr']:.1%} | "
            f"{c['within_seq']['median_of_seq_share_dr']:.1%} |\n")

    lines = [
        "# 序列内绝对 KL 降幅：按 base KL 和熵分箱\n\n",
        f"数据：`{Path(args.run_dir).resolve()}`，step 1→500。"
        f"全池 KL {analysis['overall']['base_kl_sum']:.1f}→"
        f"{analysis['overall']['kl_sum_500']:.1f}，"
        f"绝对降幅 {analysis['overall']['absolute_drop']:.1f}"
        f"（相对 {analysis['overall']['relative_drop']:.1%}）。"
        "dR=RKL1−RKL500；rel=1−RKL500/RKL1（RKL1>0）。"
        "“序列内份额”是先算每条序列在该箱的 dR 占该序列总 dR 的比例，"
        "再对 64 条序列取中位。\n\n",
        "## 按 base RKL 分箱\n\n",
        "| RKL1 区间 | 位置数 | 占位置 | RKL1 中位 | dR 中位 | 相对降幅中位 | 占总 dR | 序列内份额中位 |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for k, c in analysis["marginal_base_kl"].items():
        lines.append(row(k, c))
    for title, key in [("按学生熵 H_S 分箱", "marginal_h_s"),
                       ("按教师熵 H_T 分箱", "marginal_h_t")]:
        lines.append(f"\n## {title}\n\n")
        lines.append("| 熵区间 | 位置数 | 占位置 | RKL1 中位 | dR 中位 | 相对降幅中位 | 占总 dR | 序列内份额中位 |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for k, c in analysis[key].items():
            lines.append(row(k, c))
    for title, key in [("RKL1 × H_S 的 dR 中位", "kl_x_h_s"),
                       ("RKL1 × H_T 的 dR 中位", "kl_x_h_t")]:
        lines.append(f"\n## {title}\n\n")
        lines.append("| RKL1 区间 | " +
                     " | ".join(bin_label(lo, hi) for lo, hi in
                                zip(H_BINS_2D[:-1], H_BINS_2D[1:])) + " |\n")
        lines.append("|---|" + "---:|" * (len(H_BINS_2D) - 1) + "\n")
        for xlo, xhi in zip(KL_BINS_2D[:-1], KL_BINS_2D[1:]):
            cells = []
            for ylo, yhi in zip(H_BINS_2D[:-1], H_BINS_2D[1:]):
                c = analysis[key][f"{bin_label(xlo, xhi)}x{bin_label(ylo, yhi)}"]
                cells.append("—" if c is None else f"{c['median_dr']:.2f} (n={c['n']})")
            lines.append(f"| {bin_label(xlo, xhi)} | " + " | ".join(cells) + " |\n")
    (out / "REPORT_zh.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
