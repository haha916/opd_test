#!/usr/bin/env python
"""Per-quadrant RKL / FKL / entropy view of held-out position dumps.

Same quadrant definition as ``analyze_heldout_stratified.py`` / the training
masks: a position is HH/HL/LH/LL by the BASE student entropy ``hs_base`` and
teacher entropy ``ht_base`` at threshold 1 nat.

For each input npz (old repl64, or the prompt-disjoint re-evaluations) and
each arm this reports, per quadrant:
  * loss-relevant KL reduction (RKL arms -> RKL, FKL arms -> FKL),
  * entropy change  mean hs_<arm> - mean hs_base  (nats),
plus the quadrant composition and base absolute values.

Usage:
  python -I scripts/analysis/analyze_holdout_quadrant.py \
    --npz repl64=outputs/bal_joint4_20261129/eval/holdout_position_kl.npz \
          restdisjoint=.../holdout_restdisjoint_position_kl.npz \
          benchstudent=.../holdout_benchstudent_position_kl.npz \
    --out outputs/bal_joint4_20261129/eval/holdout_quadrant_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = {
    "hh_rkl": "rkl", "hh_fkl": "fkl",
    "hl_rkl": "rkl", "hl_fkl": "fkl",
    "lh_rkl": "rkl", "lh_fkl": "fkl",
    "ll_rkl": "rkl", "ll_fkl": "fkl",
}
QUADS = ("HH", "HL", "LH", "LL")


def quadrant_masks(hs, ht):
    return {
        "HH": (hs >= 1) & (ht >= 1),
        "HL": (hs >= 1) & (ht < 1),
        "LH": (hs < 1) & (ht >= 1),
        "LL": (hs < 1) & (ht < 1),
    }


def red(base, arm, mask):
    b = float(base[mask].mean()) if mask.any() else np.nan
    a = float(arm[mask].mean()) if mask.any() else np.nan
    if not np.isfinite(b) or b == 0:
        return np.nan
    return (b - a) / b


def cell(v, pct=True):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100:+.1f}%" if pct else f"{v:.3f}"


def analyze(label, path):
    if not Path(path).exists():
        return None
    d = np.load(path, allow_pickle=False)
    hs_b = d["hs_base"]
    ht_b = d["ht_base"]
    qm = quadrant_masks(hs_b, ht_b)
    n = len(hs_b)
    rkl_b = d["rkl_base"]
    fkl_b = d["fkl_base"]

    out = {"label": label, "path": str(path), "n": int(n)}
    # quadrant composition + base absolutes
    comp = []
    for q in QUADS:
        m = qm[q]
        comp.append({
            "quad": q, "n": int(m.sum()), "share": float(m.mean()),
            "rkl_b": float(rkl_b[m].mean()) if m.any() else np.nan,
            "fkl_b": float(fkl_b[m].mean()) if m.any() else np.nan,
            "hs_b": float(hs_b[m].mean()) if m.any() else np.nan,
            "ht_b": float(ht_b[m].mean()) if m.any() else np.nan,
        })
    out["comp"] = comp

    arms = {}
    for arm, loss in ARMS.items():
        if f"rkl_{arm}" not in d:
            continue
        rec = {"loss": loss}
        rkl_a = d[f"rkl_{arm}"]
        fkl_a = d[f"kl_{arm}"] if f"kl_{arm}" in d else d[f"fkl_{arm}"]
        hs_a = d[f"hs_{arm}"] if f"hs_{arm}" in d else None
        per = {}
        for q in QUADS + ("ALL",):
            m = qm[q] if q != "ALL" else np.ones(n, dtype=bool)
            e = {
                "rkl_red": red(rkl_b, rkl_a, m),
                "fkl_red": red(fkl_b, fkl_a, m),
            }
            if hs_a is not None:
                e["d_hs"] = float(hs_a[m].mean() - hs_b[m].mean()) \
                    if m.any() else np.nan
            per[q] = e
        rec["per"] = per
        arms[arm] = rec
    out["arms"] = arms
    return out


def fmt_set(res):
    if res is None:
        return [f"（缺 {res}）"]
    lines = [f"### {res['label']}", "",
             f"位置数 {res['n']:,}（`{Path(res['path']).name}`）", ""]
    lines.append("**分象限 loss-relevant KL 降幅**（RKL 臂看 RKL，FKL 臂看 FKL）")
    lines.append("")
    cols = ["总体"] + list(QUADS)
    lines.append("| arm | loss | " + " | ".join(cols) + " |")
    lines.append("|---|---|" + "---:|" * len(cols))
    for arm, rec in res["arms"].items():
        key = rec["loss"] + "_red"
        cells = [cell(rec["per"]["ALL" if q == "总体" else q][key])
                 for q in cols]
        lines.append(f"| {arm} | {rec['loss']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("**分象限学生熵变化**（mean hs_arm − mean hs_base, nats）")
    lines.append("")
    lines.append("| arm | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---:|" * len(cols))
    for arm, rec in res["arms"].items():
        if "d_hs" not in rec["per"]["ALL"]:
            lines.append(f"| {arm} | " + " | ".join(["—"] * len(cols)) + " |")
            continue
        cells = [cell(rec["per"]["ALL" if q == "总体" else q].get("d_hs"),
                      pct=False) for q in cols]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("**象限构成与 base 绝对值**")
    lines.append("")
    lines.append("| 象限 | n | 占比 | base RKL | base FKL | base hs | teacher ht |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for c in res["comp"]:
        lines.append(
            f"| {c['quad']} | {c['n']:,} | {c['share'] * 100:.1f}% | "
            f"{c['rkl_b']:.3f} | {c['fkl_b']:.3f} | "
            f"{c['hs_b']:.3f} | {c['ht_b']:.3f} |")
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True,
                    help="label=path pairs")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    results = []
    for spec in args.npz:
        label, path = spec.split("=", 1)
        results.append(analyze(label, path))

    md = ["# Held-out 分象限 RKL / FKL / 熵（阈值 1 nat，base hs/ht 定象限）", ""]
    md.append("旧 repl64 与训练共用 query（污染），restdisjoint / benchstudent "
              "题目均未见；同象限定义与训练 mask 一致。")
    md.append("")
    for res in results:
        md += fmt_set(res)
    text = "\n".join(md)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"saved {args.out}")
    if args.json:
        keep = [{k: v for k, v in (r or {}).items() if k != "arms"}
                for r in results]
        Path(args.json).write_text(json.dumps(keep, ensure_ascii=False,
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
