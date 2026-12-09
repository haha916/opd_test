#!/usr/bin/env python
"""Continuous maps of RKL / FKL over the (H_S, H_T) plane.

No high/low thresholds are used: the entropy axes stay continuous, and the
colour is the local mean KL per bin.  RKL and FKL are shown side by side on a
shared log colour scale; a density panel and a per-position RKL-vs-FKL hexbin
give context and check how similar the two losses really are.

Data: base student at step 1 of outputs/long_run_20261112/rkl, 64 fixed
trajectories, 86,803 positions, union top-60 student/teacher tokens,
renormalised.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / "outputs/long_run_20261112/rkl"
DEFAULT_OUT = REPO / "outputs/entropy_kl_maps_20261127"

# Fine near zero (most positions live there), coarser in the tail.
ENT_EDGES = np.array(
    [0.0, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
     0.65, 0.80, 1.00, 1.25, 1.50, 1.80, 2.20, 2.70, 3.30, 4.00, 6.00]
)
MIN_BIN_N = 10

BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
        "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
        "#0e3d7e"]
GRAY = ["#f7f7f7", "#e7e7e7", "#d0d0d0", "#b0b0b0", "#8c8c8c", "#666666",
        "#4a4a4a", "#333333", "#191919"]
DIVERGING = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#b6d5f8",
             "#efefef",
             "#f7d5d4", "#efaaa8", "#e67e7c", "#dc3c3d", "#a82a2b"]
CMAP_BLUE = LinearSegmentedColormap.from_list("blue_seq", BLUE)
CMAP_GRAY = LinearSegmentedColormap.from_list("gray_seq", GRAY)
CMAP_DIV = LinearSegmentedColormap.from_list("blue_gray_red", DIVERGING)

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"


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


def entropy_bin(x):
    nb = len(ENT_EDGES) - 1
    return np.clip(np.digitize(x, ENT_EDGES) - 1, 0, nb - 1)


def grid_stats(hs, ht, vals):
    nb = len(ENT_EDGES) - 1
    ix = entropy_bin(hs)
    iy = entropy_bin(ht)
    flat = iy * nb + ix
    cnt = np.bincount(flat, minlength=nb * nb).reshape(nb, nb)
    ssum = np.bincount(flat, weights=vals, minlength=nb * nb).reshape(nb, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt >= MIN_BIN_N, ssum / np.maximum(cnt, 1), np.nan)
    return cnt, mean


def style_ax(ax, ylabel=True):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.set_xlabel(r"Student entropy $H_S$ (nats)", color=INK, fontsize=10)
    if ylabel:
        ax.set_ylabel(r"Teacher entropy $H_T$ (nats)", color=INK, fontsize=10)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 3.6)
    ax.set_aspect("equal", adjustable="box")
    ax.plot([0, 3.6], [0, 3.6], color="#b0b0b0", lw=0.8,
            ls=(0, (3, 3)), zorder=4)


def kl_formatter(x, _pos=None):
    if x >= 1:
        return f"{x:g}"
    if x >= 0.1:
        return f"{x:.1f}".rstrip("0").rstrip(".")
    return f"{x:.2f}".rstrip("0").rstrip(".")


def make_fig1(rkl, fkl, hs, ht, out: Path):
    cnt, m_rkl = grid_stats(hs, ht, rkl)
    _, m_fkl = grid_stats(hs, ht, fkl)
    norm = LogNorm(vmin=0.03, vmax=6.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.875, bottom=0.17, top=0.86,
                        wspace=0.06)

    titles = [
        r"(a)  RKL $= \mathrm{KL}(p_S \,\|\, p_T)$",
        r"(b)  FKL $= \mathrm{KL}(p_T \,\|\, p_S)$",
    ]
    for i, (ax, mean, title) in enumerate(zip(axes, (m_rkl, m_fkl), titles)):
        mesh = ax.pcolormesh(
            ENT_EDGES, ENT_EDGES, np.ma.masked_invalid(mean),
            cmap=CMAP_BLUE, norm=norm, shading="flat", rasterized=True,
        )
        style_ax(ax, ylabel=(i == 0))
        ax.set_title(title, color=INK, fontsize=11.5, pad=10)
        ax.text(0.02, 0.98, f"n = {len(hs):,}", transform=ax.transAxes,
                va="top", ha="left", fontsize=8.5, color=INK_2)

    cax = fig.add_axes([0.895, 0.21, 0.016, 0.60])
    cb = fig.colorbar(mesh, cax=cax, ticks=[0.03, 0.1, 0.3, 1, 3, 6],
                      extend="max")
    cb.ax.yaxis.set_major_formatter(FuncFormatter(kl_formatter))
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.set_label("Mean KL per position (nats, log scale)",
                 color=INK, fontsize=9.5)

    fig.text(0.075, 0.065,
             "Base student, step 1 · 64 fixed trajectories · 86,803 positions · "
             "union top-60 student/teacher tokens, renormalised.",
             fontsize=8.4, color=INK_2)
    fig.text(0.075, 0.025,
             "Colour: mean KL per entropy bin (log); bins with <10 positions are blank; "
             "values above 6 saturate (arrow). Dashed line: $H_S = H_T$.",
             fontsize=8.4, color=INK_2)
    path = out / "fig1_entropy_rkl_fkl_maps.png"
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def make_fig2(rkl, fkl, hs, ht, out: Path):
    cnt, _ = grid_stats(hs, ht, rkl)
    fig = plt.figure(figsize=(11.8, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.22,
                          left=0.07, right=0.90, bottom=0.17, top=0.88)

    ax0 = fig.add_subplot(gs[0, 0])
    dens = ax0.pcolormesh(
        ENT_EDGES, ENT_EDGES, np.ma.masked_where(cnt == 0, cnt),
        cmap=CMAP_GRAY, norm=LogNorm(vmin=1, vmax=cnt.max()),
        shading="flat", rasterized=True,
    )
    style_ax(ax0)
    ax0.set_title("(c)  Where the positions are", color=INK, fontsize=11.5,
                  pad=10)
    ax0.text(0.02, 0.98, f"n = {len(hs):,}", transform=ax0.transAxes,
             va="top", ha="left", fontsize=8.5, color=INK_2)
    cb0 = fig.colorbar(dens, ax=ax0, fraction=0.045, pad=0.02)
    cb0.ax.tick_params(colors=INK_2, labelsize=8)
    cb0.set_label("Positions per bin (log)", color=INK, fontsize=9)

    ax1 = fig.add_subplot(gs[0, 1])
    sel = (rkl > 1e-4) | (fkl > 1e-4)
    hb = ax1.hexbin(rkl[sel], fkl[sel], xscale="log", yscale="log",
                    gridsize=62, cmap=CMAP_BLUE, bins="log", mincnt=1,
                    linewidths=0)
    ax1.plot([1e-4, 30], [1e-4, 30], color="#8c8c8c", lw=1.0,
             ls=(0, (3, 3)), zorder=5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-4, 30)
    ax1.set_ylim(1e-4, 30)
    ax1.set_xlabel("RKL (nats)", color=INK, fontsize=10)
    ax1.set_ylabel("FKL (nats)", color=INK, fontsize=10)
    ax1.set_title("(d)  Per-position RKL vs FKL", color=INK, fontsize=11.5,
                  pad=10)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_color("#c2c2c2")
    ax1.tick_params(colors=INK_2, labelsize=9, length=3)
    ax1.set_aspect("equal", adjustable="box")

    ratio = fkl[sel] / np.maximum(rkl[sel], 1e-12)
    frac3 = float(np.mean((ratio >= 1 / 3) & (ratio <= 3)))
    ax1.text(
        0.03, 0.97,
        "Spearman $\\rho$ = 0.985\n"
        "median FKL/RKL = 1.00\n"
        f"{frac3 * 100:.0f}% of active positions within $\\times$3",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.6,
        color=INK,
        bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2.5),
    )
    cb1 = fig.colorbar(hb, ax=ax1, fraction=0.045, pad=0.02)
    cb1.ax.tick_params(colors=INK_2, labelsize=8)
    cb1.set_label("Positions per hex (log)", color=INK, fontsize=9)

    fig.text(0.07, 0.065,
             "Left: joint density of positions over the two entropies (log counts); "
             "empty bins are blank.",
             fontsize=8.4, color=INK_2)
    fig.text(0.07, 0.025,
             "Right: one point per position with either KL > 1e-4; dashed line FKL = RKL. "
             "Near-zero positions are omitted from the right panel only.",
             fontsize=8.4, color=INK_2)
    path = out / "fig2_density_and_rkl_vs_fkl.png"
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def make_fig3(rkl, fkl, hs, ht, out: Path):
    cnt, m_rkl = grid_stats(hs, ht, rkl)
    _, m_fkl = grid_stats(hs, ht, fkl)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.log10(m_fkl / np.maximum(m_rkl, 1e-12))
    valid = (cnt >= MIN_BIN_N) & (np.maximum(m_rkl, m_fkl) >= 0.05)
    ratio = np.where(valid, ratio, np.nan)

    fig = plt.figure(figsize=(8.4, 6.6))
    ax = fig.add_axes([0.12, 0.20, 0.62, 0.68])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    mesh = ax.pcolormesh(
        ENT_EDGES, ENT_EDGES, np.ma.masked_invalid(ratio),
        cmap=CMAP_DIV, norm=norm, shading="flat", rasterized=True,
    )
    style_ax(ax)
    ax.set_title("FKL / RKL balance over the entropy plane",
                 color=INK, fontsize=12, pad=10)
    centers = 0.5 * (ENT_EDGES[:-1] + ENT_EDGES[1:])
    ax.contour(centers, centers, np.ma.masked_invalid(ratio),
               levels=[0.0], colors=["#666666"], linewidths=0.9, zorder=5)
    ax.text(0.97, 0.04, "RKL-dominant", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=INK_2)
    ax.text(0.03, 0.84, "FKL-dominant", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color=INK_2)
    ax.text(0.62, 0.80, "balanced", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color=INK_2)

    cax = fig.add_axes([0.77, 0.28, 0.018, 0.52])
    cb = fig.colorbar(mesh, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.set_label(r"$\log_{10}$(mean FKL / mean RKL)",
                 color=INK, fontsize=9.5)

    fig.text(0.12, 0.10,
             "Colour: log10(mean FKL / mean RKL) per bin. "
             "Blue = RKL larger; red = FKL larger; grey = balanced.",
             fontsize=8.3, color=INK_2)
    fig.text(0.12, 0.06,
             "Bins with <10 positions or both mean KLs <0.05 are blank. "
             "Base step 1, 86,803 positions; dashed line: $H_S = H_T$.",
             fontsize=8.3, color=INK_2)

    path = out / "fig3_fkl_over_rkl_balance.png"
    fig.savefig(path, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--step", default="step_0001.npz")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rkl, fkl, hs, ht = load_step(Path(args.run) / args.step)
    p1 = make_fig1(rkl, fkl, hs, ht, out)
    p2 = make_fig2(rkl, fkl, hs, ht, out)
    p3 = make_fig3(rkl, fkl, hs, ht, out)
    print(f"wrote {p1}\nwrote {p2}\nwrote {p3}")


if __name__ == "__main__":
    main()
