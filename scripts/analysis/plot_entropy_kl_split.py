#!/usr/bin/env python
"""Separate the KL-decreased (blue) and KL-increased (red) positions.

For each training run, a 2x2 panel:
  rows = RKL / FKL
  cols = decreased / increased
Each bin contributes at most 20 (blue) / 10 (red) randomly chosen points,
so dense entropy regions do not dominate.  Colour = |drop| (nats, log), size ∝ log base KL.

Data: base step 1; after = step 500 of full-position RKL / FKL (lr 1e-6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter

REPO = Path(__file__).resolve().parents[2]
RKL_RUN = REPO / "outputs/long_run_20261112/rkl"
FKL_RUN = REPO / "outputs/long_run_20261112/fkl"
DEFAULT_OUT = REPO / "outputs/entropy_kl_maps_20261127"

BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
        "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
        "#0e3d7e"]
RED = ["#fdf0ef", "#f7d5d4", "#efaaa8", "#e67e7c", "#dc3c3d", "#a82a2b",
       "#7a1d1e"]
CMAP_BLUE = LinearSegmentedColormap.from_list("blue_seq", BLUE)
CMAP_RED = LinearSegmentedColormap.from_list("red_seq", RED)

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"
ACTIVE = 0.2
PER_BIN_BLUE = 20
PER_BIN_RED = 10
BAL_EDGES = np.array([0.0, 0.02, 0.05, 0.10, 0.18, 0.30, 0.45, 0.65,
                      0.90, 1.20, 1.60, 2.10, 2.80, 3.80, 6.00])


def balanced(hs, ht, mask, per_bin, seed=0):
    """Cap every (H_S, H_T) bin at per_bin randomly chosen points."""
    nb = len(BAL_EDGES) - 1
    ix = np.clip(np.digitize(hs, BAL_EDGES) - 1, 0, nb - 1)
    iy = np.clip(np.digitize(ht, BAL_EDGES) - 1, 0, nb - 1)
    flat = iy * nb + ix
    rng = np.random.default_rng(seed)
    keep = []
    for b in np.unique(flat[mask]):
        idx = np.where(mask & (flat == b))[0]
        if len(idx) > per_bin:
            idx = rng.choice(idx, per_bin, replace=False)
        keep.append(idx)
    return np.concatenate(keep) if keep else np.empty(0, dtype=int)


def load_step(path: Path):
    d = np.load(path)
    ids = d["u_ids"]
    valid = ids >= 0
    with np.errstate(invalid="ignore"):
        ls = np.where(valid, d["u_s_logp"].astype(np.float64), -np.inf)
        lt = np.where(valid, d["u_t_logp"].astype(np.float64), -np.inf)
        ls = ls - np.logaddexp.reduce(ls, axis=1)[:, None]
        lt = lt - np.logaddexp.reduce(lt, axis=1)[:, None]
        ps = np.exp(ls)
        pt = np.exp(lt)
        rkl = np.where(valid, ps * (ls - lt), 0.0).sum(1)
        fkl = np.where(valid, pt * (lt - ls), 0.0).sum(1)
        hs = -np.where(valid, ps * ls, 0.0).sum(1)
        ht = -np.where(valid, pt * lt, 0.0).sum(1)
    return rkl, fkl, hs, ht


def kl_formatter(x, _pos=None):
    if x >= 1:
        return f"{x:g}"
    if x >= 0.1:
        return f"{x:.1f}".rstrip("0").rstrip(".")
    return f"{x:.2f}".rstrip("0").rstrip(".")


def panel(ax, hs, ht, base, drop, group, cmap, norm, title, show_xlabel,
          show_ylabel):
    size = 2.0 + 10.0 * np.log10(1.0 + base[group]) / np.log10(
        1.0 + base.max())
    order = np.argsort(np.abs(drop[group]))
    ax.scatter(
        hs[group][order], ht[group][order],
        c=np.abs(drop[group][order]), cmap=cmap, norm=norm,
        s=size[order], alpha=0.65, linewidths=0, rasterized=True,
    )
    ax.plot([0, 3.6], [0, 3.6], color="#b0b0b0", lw=0.8,
            ls=(0, (3, 3)), zorder=5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=8.5, length=3)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 3.6)
    ax.set_aspect("equal", adjustable="box")
    if show_xlabel:
        ax.set_xlabel(r"Student entropy $H_S$ (nats)", color=INK, fontsize=9.5)
    if show_ylabel:
        ax.set_ylabel(r"Teacher entropy $H_T$ (nats)", color=INK, fontsize=9.5)
    ax.set_title(title, color=INK, fontsize=10.2, pad=8)
    return ScalarMappable(norm=norm, cmap=cmap)


def make_figure(base, after, run_label, out: Path, fname: str):
    rkl1, fkl1, hs, ht = base
    rkl5, fkl5, _, _ = after
    norm = LogNorm(vmin=0.02, vmax=10.0)

    fig = plt.figure(figsize=(13.4, 10.8))
    ax00 = fig.add_axes([0.085, 0.57, 0.33, 0.34])
    ax01 = fig.add_axes([0.475, 0.57, 0.33, 0.34])
    ax10 = fig.add_axes([0.085, 0.12, 0.33, 0.34])
    ax11 = fig.add_axes([0.475, 0.12, 0.33, 0.34])

    specs = [
        (ax00, rkl1, rkl5, "RKL", "↓ decreased", CMAP_BLUE, "(a)", False, True),
        (ax01, rkl1, rkl5, "RKL", "↑ increased", CMAP_RED, "(b)", False, False),
        (ax10, fkl1, fkl5, "FKL", "↓ decreased", CMAP_BLUE, "(c)", True, True),
        (ax11, fkl1, fkl5, "FKL", "↑ increased", CMAP_RED, "(d)", True, False),
    ]
    sm_blue = sm_red = None
    for ax, b, a, metric, kind, cmap, letter, sx, sy in specs:
        drop = b - a
        group = ((b > ACTIVE) & (drop > 0)) if "↓" in kind else \
            ((b > ACTIVE) & (drop < 0))
        per_bin = PER_BIN_BLUE if "↓" in kind else PER_BIN_RED
        sel = balanced(hs, ht, group, per_bin)
        n = int(len(sel))
        n_all = int(group.sum())
        med = float(np.median(np.abs(drop[group])))
        title = (f"{letter}  {run_label} · {metric} {kind}\n"
                 f"sample {n:,} / {n_all:,} (≤{per_bin}/bin) · "
                 f"median |Δ| = {med:.2f} nats")
        sm = panel(ax, hs, ht, b, drop, sel, cmap, norm, title,
                   show_xlabel=sx, show_ylabel=sy)
        if "↓" in kind:
            sm_blue = sm
        else:
            sm_red = sm

    cax_b = fig.add_axes([0.03, 0.22, 0.012, 0.60])
    cb_b = fig.colorbar(sm_blue, cax=cax_b, extend="max",
                        ticks=[0.02, 0.1, 0.5, 2.0, 10.0])
    cb_b.ax.yaxis.set_major_formatter(FuncFormatter(kl_formatter))
    cb_b.ax.tick_params(colors=INK_2, labelsize=8)
    cb_b.ax.set_title("KL\ndecrease\n(nats, log)", color=INK, fontsize=8.2,
                      pad=5)

    cax_r = fig.add_axes([0.86, 0.22, 0.012, 0.60])
    cb_r = fig.colorbar(sm_red, cax=cax_r, extend="max",
                        ticks=[0.02, 0.1, 0.5, 2.0, 10.0])
    cb_r.ax.yaxis.set_major_formatter(FuncFormatter(kl_formatter))
    cb_r.ax.tick_params(colors=INK_2, labelsize=8)
    cb_r.ax.set_title("KL\nincrease\n(nats, log)", color=INK, fontsize=8.2,
                      pad=5)

    fig.text(0.085, 0.052,
             "Balanced sample: at most 20 (blue) / 10 (red) randomly chosen points "
             "per 14×14 entropy bin; active = base KL ≥ 0.2.",
             fontsize=8.1, color=INK_2)
    fig.text(0.085, 0.022,
             "Colour = |KL₁ − KL₅₀₀| (nats, log); size ∝ log base KL. "
             f"Full counts in the titles. 64 fixed trajectories, full-position "
             f"{run_label}, 500 steps, lr 1e-6.",
             fontsize=8.1, color=INK_2)

    path = out / fname
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = load_step(RKL_RUN / "step_0001.npz")
    rkl_after = load_step(RKL_RUN / "step_0500.npz")
    fkl_after = load_step(FKL_RUN / "step_0500.npz")

    p1 = make_figure(base, rkl_after, "full-RKL", out,
                     "fig10_split_fullrkl.png")
    p2 = make_figure(base, fkl_after, "full-FKL", out,
                     "fig11_split_fullfkl.png")
    print(f"wrote {p1}\nwrote {p2}")


if __name__ == "__main__":
    main()
