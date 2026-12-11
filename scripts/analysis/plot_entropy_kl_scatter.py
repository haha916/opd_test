#!/usr/bin/env python
"""3D scatter of every position in (H_S, H_T, log KL), coloured by KL drop.

No binning: one point per token position.  Two panels per training:
left = RKL, right = FKL.

  x, y  : student / teacher entropy
  z     : log10(1 + base KL)
  colour: absolute drop KL_base - KL_step500 (nats), clipped to [-0.5, 3]
  size  : base KL (bigger = larger base KL)

Positions with base KL < 0.2 are drawn as tiny grey context so the active
cloud stays readable; all 86,803 positions are still plotted.

Data: base step 1; after = step 500 of full-position RKL / FKL (lr 1e-6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

REPO = Path(__file__).resolve().parents[2]
RKL_RUN = REPO / "outputs/long_run_20261112/rkl"
FKL_RUN = REPO / "outputs/long_run_20261112/fkl"
DEFAULT_OUT = REPO / "outputs/entropy_kl_maps_20261127"

BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
        "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
        "#0e3d7e"]
DIVERGING = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#b6d5f8",
             "#efefef",
             "#f7d5d4", "#efaaa8", "#e67e7c", "#dc3c3d", "#a82a2b"]
CMAP_DROP = LinearSegmentedColormap.from_list(
    "red_gray_blue", list(reversed(DIVERGING)))

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"
GREY = "#c2c2c2"
VMIN, VMAX = -0.5, 3.0
ACTIVE = 0.2
PER_BIN = 20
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


def style_3d(ax):
    ax.set_facecolor(SURFACE)
    ax.xaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_edgecolor("#e7e7e7")
        axis.line.set_color("#c2c2c2")
    ax.grid(True, color="#e7e7e7", linewidth=0.5)
    ax.tick_params(colors=INK_2, labelsize=8, pad=1)
    ax.set_xlabel(r"Student entropy $H_S$", color=INK, fontsize=9,
                  labelpad=6)
    ax.set_ylabel(r"Teacher entropy $H_T$", color=INK, fontsize=9,
                  labelpad=6)
    ax.set_zlabel(r"$\log_{10}(1+\mathrm{KL})$", color=INK, fontsize=9,
                  labelpad=7)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 3.8)
    ax.set_zlim(0, 1.2)
    ax.view_init(elev=30, azim=-55)
    ax.set_box_aspect((1.15, 1.0, 0.55))


def add_panel(ax, base_vals, after_vals, hs, ht, norm, run_label,
              metric_label, panel_label):
    drop = base_vals - after_vals
    z = np.log10(1.0 + base_vals)
    active = base_vals >= ACTIVE
    sel = balanced(hs, ht, active, PER_BIN)
    size = 2.0 + 10.0 * np.log10(1.0 + base_vals[sel]) / np.log10(
        1.0 + base_vals.max())
    order = np.argsort(drop[sel])
    ax.scatter(
        hs[sel][order], ht[sel][order], z[sel][order],
        c=np.clip(drop[sel][order], VMIN, VMAX),
        cmap=CMAP_DROP, norm=norm, s=size[order],
        alpha=0.6, linewidths=0, depthshade=False, rasterized=True,
    )
    style_3d(ax)
    ax.set_title(f"{panel_label}  {run_label} · {metric_label} "
                 f"(n = {len(sel):,}, ≤{PER_BIN}/bin)\n"
                 f"z = {metric_label} base (log) · colour = {metric_label} drop (nats) "
                 f"· size ∝ log base {metric_label}",
                 color=INK, fontsize=10.0, pad=4)
    return ScalarMappable(norm=norm, cmap=CMAP_DROP)


def make_figure(base, after, run_label, out: Path, fname: str,
                letters=("(a)", "(b)")):
    rkl1, fkl1, hs, ht = base
    rkl5, fkl5, _, _ = after
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    fig = plt.figure(figsize=(14.4, 6.2))
    ax0 = fig.add_axes([0.015, 0.10, 0.40, 0.78], projection="3d")
    ax1 = fig.add_axes([0.49, 0.10, 0.40, 0.78], projection="3d")

    add_panel(ax0, rkl1, rkl5, hs, ht, norm, run_label, "RKL", letters[0])
    sm = add_panel(ax1, fkl1, fkl5, hs, ht, norm, run_label, "FKL", letters[1])

    cax = fig.add_axes([0.91, 0.26, 0.015, 0.50])
    cb = fig.colorbar(sm, cax=cax, extend="max",
                      ticks=[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.set_label("KL drop  (nats, clipped at 3)", color=INK, fontsize=9.5)

    fig.text(0.03, 0.035,
             "Balanced sample: at most 20 randomly chosen points per 14×14 entropy bin "
             "(active = base KL ≥ 0.2). Colour = absolute drop (blue = decreased, "
             "red = increased); size ∝ log base KL.",
             fontsize=8.2, color=INK_2)
    fig.text(0.03, 0.008,
             "64 fixed trajectories; union top-60 student/teacher tokens, renormalised. "
             f"Training: full-position {run_label}, 500 steps, lr 1e-6.",
             fontsize=8.2, color=INK_2)

    path = out / fname
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def make_figure_2d(base, after, run_label, out: Path, fname: str,
                   letters=("(a)", "(b)")):
    rkl1, fkl1, hs, ht = base
    rkl5, fkl5, _, _ = after
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    fig = plt.figure(figsize=(12.8, 5.6))
    ax0 = fig.add_axes([0.065, 0.15, 0.37, 0.72])
    ax1 = fig.add_axes([0.475, 0.15, 0.37, 0.72])
    cax = fig.add_axes([0.885, 0.22, 0.014, 0.58])

    for i, (ax, b, a, label, letter) in enumerate((
        (ax0, rkl1, rkl5, "RKL", letters[0]),
        (ax1, fkl1, fkl5, "FKL", letters[1]),
    )):
        drop = b - a
        active = b >= ACTIVE
        sel = balanced(hs, ht, active, PER_BIN)
        size = 2.0 + 10.0 * np.log10(1.0 + b[sel]) / np.log10(1.0 + b.max())
        order = np.argsort(drop[sel])
        sc = ax.scatter(
            hs[sel][order], ht[sel][order],
            c=np.clip(drop[sel][order], VMIN, VMAX),
            cmap=CMAP_DROP, norm=norm, s=size[order],
            alpha=0.6, linewidths=0, rasterized=True,
        )
        ax.plot([0, 3.6], [0, 3.6], color="#b0b0b0", lw=0.8,
                ls=(0, (3, 3)), zorder=5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors=INK_2, labelsize=9, length=3)
        ax.set_xlim(0, 4.0)
        ax.set_ylim(0, 3.6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"Student entropy $H_S$ (nats)", color=INK, fontsize=10)
        if i == 0:
            ax.set_ylabel(r"Teacher entropy $H_T$ (nats)", color=INK,
                          fontsize=10)
        ax.set_title(f"{letter}  {run_label} · colour = {label} drop "
                     f"(n = {len(sel):,}, ≤{PER_BIN}/bin)",
                     color=INK, fontsize=10.5, pad=9)

    cb = fig.colorbar(sc, cax=cax, extend="max",
                      ticks=[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.set_label("KL drop  (nats, clipped at 3)", color=INK, fontsize=9.5)

    fig.text(0.065, 0.055,
             "Balanced sample: at most 20 randomly chosen points per 14×14 entropy bin "
             "(active = base KL ≥ 0.2). Colour = absolute drop (blue = decreased, "
             "red = increased); size ∝ log base KL.",
             fontsize=8.2, color=INK_2)
    fig.text(0.065, 0.018,
             "64 fixed trajectories; union top-60 student/teacher tokens, renormalised. "
             f"Training: full-position {run_label}, 500 steps, lr 1e-6.",
             fontsize=8.2, color=INK_2)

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
                     "fig6_scatter_fullrkl_drop.png", letters=("(a)", "(b)"))
    p2 = make_figure(base, fkl_after, "full-FKL", out,
                     "fig7_scatter_fullfkl_drop.png", letters=("(c)", "(d)"))
    p3 = make_figure_2d(base, rkl_after, "full-RKL", out,
                        "fig8_scatter2d_fullrkl_drop.png",
                        letters=("(a)", "(b)"))
    p4 = make_figure_2d(base, fkl_after, "full-FKL", out,
                        "fig9_scatter2d_fullfkl_drop.png",
                        letters=("(c)", "(d)"))
    print(f"wrote {p1}\nwrote {p2}\nwrote {p3}\nwrote {p4}")


if __name__ == "__main__":
    main()
