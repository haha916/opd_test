#!/usr/bin/env python
"""3D versions of the blue/red split.

For each training run, a 2x2 grid of 3D scatters:
  rows = RKL / FKL
  cols = KL decreased (blue) / KL increased (red)

Each point is one active position (base KL ≥ 0.2).  z = log10(1 + base KL);
colour is fixed per group; size ∝ log(1 + |drop|).  The grey cloud is all
active positions as context.

Data: base step 1; after = step 500 of full-position RKL / FKL (lr 1e-6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
RKL_RUN = REPO / "outputs/long_run_20261112/rkl"
FKL_RUN = REPO / "outputs/long_run_20261112/fkl"
DEFAULT_OUT = REPO / "outputs/entropy_kl_maps_20261127"

INK = "#191919"
INK_2 = "#666666"
SURFACE = "#ffffff"
GREY = "#b0b0b0"
BLUE = "#257de0"
RED = "#dc3c3d"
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


def style_3d(ax, xlabel=True, ylabel=True, zlabel=True):
    ax.set_facecolor(SURFACE)
    ax.xaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_edgecolor("#e7e7e7")
        axis.line.set_color("#c2c2c2")
    ax.grid(True, color="#e7e7e7", linewidth=0.5)
    ax.tick_params(colors=INK_2, labelsize=7.5, pad=1)
    if xlabel:
        ax.set_xlabel(r"$H_S$", color=INK, fontsize=8.5, labelpad=3)
    if ylabel:
        ax.set_ylabel(r"$H_T$", color=INK, fontsize=8.5, labelpad=3)
    if zlabel:
        ax.set_zlabel(r"$\log_{10}(1+\mathrm{KL})$", color=INK, fontsize=8.5,
                      labelpad=4)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 3.8)
    ax.set_zlim(0, 1.2)
    ax.view_init(elev=30, azim=-55)
    ax.set_box_aspect((1.15, 1.0, 0.55))


def add_panel(ax, hs, ht, base, drop, sel, color, title,
              show_x, show_y, show_z, zlog_max):
    size = 2.0 + 12.0 * np.log10(1.0 + np.abs(drop[sel])) / np.log10(
        1.0 + zlog_max)
    order = np.argsort(np.abs(drop[sel]))
    ax.scatter(
        hs[sel][order], ht[sel][order], np.log10(1.0 + base[sel][order]),
        c=color, s=size[order], alpha=0.6, linewidths=0,
        depthshade=False, rasterized=True,
    )
    style_3d(ax, xlabel=show_x, ylabel=show_y, zlabel=show_z)
    ax.set_title(title, color=INK, fontsize=9.4, pad=3)


def make_figure(base, after, run_label, out: Path, fname: str):
    rkl1, fkl1, hs, ht = base
    rkl5, fkl5, _, _ = after
    active = (rkl1 > ACTIVE) | (fkl1 > ACTIVE)

    fig = plt.figure(figsize=(14.2, 12.4))
    ax00 = fig.add_axes([0.035, 0.545, 0.40, 0.39], projection="3d")
    ax01 = fig.add_axes([0.505, 0.545, 0.40, 0.39], projection="3d")
    ax10 = fig.add_axes([0.035, 0.085, 0.40, 0.39], projection="3d")
    ax11 = fig.add_axes([0.505, 0.085, 0.40, 0.39], projection="3d")

    specs = [
        (ax00, rkl1, rkl5, "RKL", "↓ decreased", BLUE, "(a)", False, True, True),
        (ax01, rkl1, rkl5, "RKL", "↑ increased", RED, "(b)", False, False, False),
        (ax10, fkl1, fkl5, "FKL", "↓ decreased", BLUE, "(c)", True, True, True),
        (ax11, fkl1, fkl5, "FKL", "↑ increased", RED, "(d)", True, False, False),
    ]
    for ax, b, a, metric, kind, color, letter, sx, sy, sz in specs:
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
        add_panel(ax, hs, ht, b, drop, sel, color, title,
                  show_x=sx, show_y=sy, show_z=sz, zlog_max=20.0)

    fig.text(0.035, 0.042,
             "Balanced sample: at most 20 (blue) / 10 (red) randomly chosen points "
             "per 14×14 entropy bin; active = base KL ≥ 0.2. "
             "z = log10(1+base KL); size ∝ log(1+|Δ|).",
             fontsize=8.6, color=INK_2)
    fig.text(0.035, 0.014,
             "64 fixed trajectories, 86,803 positions; union top-60 student/teacher "
             f"tokens, renormalised. Training: full-position {run_label}, "
             "500 steps, lr 1e-6.",
             fontsize=8.6, color=INK_2)

    path = out / fname
    fig.savefig(path, dpi=200, facecolor=SURFACE)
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
                     "fig12_split3d_fullrkl.png")
    p2 = make_figure(base, fkl_after, "full-FKL", out,
                     "fig13_split3d_fullfkl.png")
    print(f"wrote {p1}\nwrote {p2}")


if __name__ == "__main__":
    main()
