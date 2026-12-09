#!/usr/bin/env python
"""3D KL surfaces over the (H_S, H_T) plane, coloured by the training drop.

Each figure is one training run and two panels:
  left  : height = base RKL, colour = RKL relative drop
  right : height = base FKL, colour = FKL relative drop

Height uses log10(1 + KL) so the heavy tail does not flatten the rest.
Colour is the relative drop 1 - KL500/KL1; bins with base mean KL < 0.05 are
grey (the ratio is meaningless there).  Bins with <30 positions are blank.

Data: base step 1; after = step 500 of full-position RKL / FKL (lr 1e-6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter

REPO = Path(__file__).resolve().parents[2]
RKL_RUN = REPO / "outputs/long_run_20261112/rkl"
FKL_RUN = REPO / "outputs/long_run_20261112/fkl"
DEFAULT_OUT = REPO / "outputs/entropy_kl_maps_20261127"

# Coarser than the 2D maps so the surface is not full of holes.
ENT_EDGES = np.array(
    [0.0, 0.02, 0.05, 0.10, 0.18, 0.30, 0.45, 0.65, 0.90, 1.20, 1.60,
     2.10, 2.80, 3.80, 6.00]
)
MIN_BIN_N = 30
MIN_BASE_MEAN = 0.05

BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
        "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
        "#0e3d7e"]
DIVERGING = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#b6d5f8",
             "#efefef",
             "#f7d5d4", "#efaaa8", "#e67e7c", "#dc3c3d", "#a82a2b"]
# For drops, positive (KL decreased) must be blue and negative red.
CMAP_DROP = LinearSegmentedColormap.from_list(
    "red_gray_blue", list(reversed(DIVERGING)))
# Main encoding: sequential blue 0 -> 1 for the relative drop.  The few bins
# where KL increased are painted with the reserved critical red instead.
CMAP_SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE)
RED = "#dc3c3d"

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"
GREY_BIN = "#d9d9d9"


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


def grid_stats(hs, ht, vals):
    nb = len(ENT_EDGES) - 1
    ix = np.clip(np.digitize(hs, ENT_EDGES) - 1, 0, nb - 1)
    iy = np.clip(np.digitize(ht, ENT_EDGES) - 1, 0, nb - 1)
    flat = iy * nb + ix
    cnt = np.bincount(flat, minlength=nb * nb).reshape(nb, nb)
    ssum = np.bincount(flat, weights=vals, minlength=nb * nb).reshape(nb, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = ssum / np.maximum(cnt, 1)
    return cnt, mean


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
                  labelpad=5)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 3.8)
    ax.set_zlim(0, 1.2)
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((1.15, 1.0, 0.55))


def add_panel(ax, base_vals, after_vals, hs, ht, norm, run_label,
              metric_label, panel_label):
    cnt, bmean = grid_stats(hs, ht, base_vals)
    _, amean = grid_stats(hs, ht, after_vals)
    valid = cnt >= MIN_BIN_N
    drop = bmean - amean

    z = np.log10(1.0 + bmean)
    z = np.where(valid, z, np.nan)

    colors = CMAP_SEQ(norm(np.clip(drop, 0.02, 15.0)))
    colors[~valid, 3] = 0.0
    colors[valid & (drop < 0.0)] = to_rgba(RED)

    nb = len(ENT_EDGES) - 1
    centers = 0.5 * (ENT_EDGES[:-1] + ENT_EDGES[1:])
    X, Y = np.meshgrid(centers, centers)
    ax.plot_surface(
        X, Y, np.ma.masked_invalid(z),
        facecolors=colors, rstride=1, cstride=1,
        linewidth=0.15, edgecolor="white", antialiased=True, shade=False,
        zorder=2,
    )
    style_3d(ax)
    ax.set_title(f"{panel_label}  {run_label}\n"
                 f"height = {metric_label} base (log) · colour = {metric_label} drop (nats)",
                 color=INK, fontsize=10.5, pad=4)
    return ScalarMappable(norm=norm, cmap=CMAP_SEQ)


def make_figure(base, after, run_label, out: Path, fname: str,
                letters=("(a)", "(b)")):
    rkl1, fkl1, hs, ht = base
    rkl5, fkl5, _, _ = after
    norm = LogNorm(vmin=0.02, vmax=15.0)

    fig = plt.figure(figsize=(14.4, 6.2))
    ax0 = fig.add_axes([0.015, 0.10, 0.40, 0.78], projection="3d")
    ax1 = fig.add_axes([0.49, 0.10, 0.40, 0.78], projection="3d")

    add_panel(ax0, rkl1, rkl5, hs, ht, norm, run_label, "RKL", letters[0])
    sm = add_panel(ax1, fkl1, fkl5, hs, ht, norm, run_label, "FKL", letters[1])

    cax = fig.add_axes([0.91, 0.26, 0.015, 0.50])
    cb = fig.colorbar(sm, cax=cax,
                      ticks=[0.02, 0.1, 0.5, 2.0, 10.0], extend="max")
    cb.ax.yaxis.set_major_formatter(FuncFormatter(kl_formatter))
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.set_label(r"KL drop  $\mathrm{KL}_1 - \mathrm{KL}_{500}$  (nats, log)",
                 color=INK, fontsize=9.5)

    fig.text(0.03, 0.035,
             "Height: log10(1 + base KL), base = step 1. "
             "Colour: absolute drop $\\mathrm{KL}_1 - \\mathrm{KL}_{500}$ (nats, log); "
             "red = KL increased. Bins with <30 positions are blank.",
             fontsize=8.2, color=INK_2)
    fig.text(0.03, 0.008,
             "64 fixed trajectories, 86,803 positions; union top-60 student/teacher "
             "tokens, renormalised.  Training: full-position "
             f"{run_label}, 500 steps, lr 1e-6.",
             fontsize=8.2, color=INK_2)

    path = out / fname
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def kl_formatter(x, _pos=None):
    if x >= 1:
        return f"{x:g}"
    if x >= 0.1:
        return f"{x:.1f}".rstrip("0").rstrip(".")
    return f"{x:.2f}".rstrip("0").rstrip(".")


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
                     "fig4_3d_fullrkl_drop.png", letters=("(a)", "(b)"))
    p2 = make_figure(base, fkl_after, "full-FKL", out,
                     "fig5_3d_fullfkl_drop.png", letters=("(c)", "(d)"))
    print(f"wrote {p1}\nwrote {p2}")


if __name__ == "__main__":
    main()
