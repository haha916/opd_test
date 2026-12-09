#!/usr/bin/env python
"""Compare full-coverage vs partial-coverage RKL training on high-H_S/high-H_T
positions with large base RKL.

Region H (``broad_broad``): H_S >= 0.5, H_T >= 0.5, RKL_1 > 0.2, n=8,976.
  - full arm   : RKL at all 8,976 positions
  - partial arm: RKL at a stratified random 3,600-position subset (seed 0)

Per-position RKL/FKL come from ``eval_pool_position_kl.py`` on the exact
64-trajectory training pool, so the complement can be split into
"high-set positions that were not selected" and "positions outside H".
Held-out numbers come from ``eval_holdout_kl.py`` (fixed repl-64 trajectories)
and ``eval_teacher_eval_kl.py`` (teacher-generated benchmark trajectories).

Example:
  python -I scripts/analysis/analyze_high_full_vs_partial.py \
    --position-kl outputs/highbb_full_vs_partial_20261127/eval/pool_position_kl.npz \
    --positions-npz outputs/shape_arms_20261116/positions_bb3600.npz \
    --full-metrics outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl \
    --partial-metrics outputs/bb3600_rkl_lr3e6_20261126/train/metrics.jsonl \
    --repl64 outputs/highbb_full_vs_partial_20261127/eval/holdout_repl64.json \
    --teacher-eval outputs/highbb_full_vs_partial_20261127/eval/teacher_eval_kl.json \
    --out-dir outputs/highbb_full_vs_partial_20261127
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RKL_BANDS = [
    ("0.2-0.5", 0.2, 0.5),
    ("0.5-1", 0.5, 1.0),
    ("1-2", 1.0, 2.0),
    ("2+", 2.0, float("inf")),
]


def pct(x):
    return f"{100 * x:+.1f}%"


def mean_or_nan(a):
    return float(a.mean()) if len(a) else float("nan")


def group_stats(rkl_base, rkl_model, fkl_base, fkl_model, mask,
                global_rkl_drop, global_fkl_drop):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    br, mr = mean_or_nan(rkl_base[mask]), mean_or_nan(rkl_model[mask])
    bf, mf = mean_or_nan(fkl_base[mask]), mean_or_nan(fkl_model[mask])
    drop_r = n * (br - mr)
    drop_f = n * (bf - mf)
    return {
        "n": n,
        "rkl_base": br,
        "rkl_model": mr,
        "rkl_reduction": (br - mr) / br if br else float("nan"),
        "rkl_abs_drop": br - mr,
        "fkl_base": bf,
        "fkl_model": mf,
        "fkl_reduction": (bf - mf) / bf if bf else float("nan"),
        "fkl_abs_drop": bf - mf,
        "rkl_contrib_share": (drop_r / global_rkl_drop
                              if global_rkl_drop else float("nan")),
        "fkl_contrib_share": (drop_f / global_fkl_drop
                              if global_fkl_drop else float("nan")),
    }


def load_metrics(path):
    rows = [json.loads(line) for line in open(path)]
    return rows[0], rows[-1]


def decomp(r0, r1, key):
    n_all = r0["n_positions_all"]
    frac = r0["n_positions_selected"] / n_all
    all0, all1 = r0[f"mean_{key}_all"], r1[f"mean_{key}_all"]
    sel0, sel1 = r0[f"mean_{key}_selected"], r1[f"mean_{key}_selected"]
    comp0 = (all0 - frac * sel0) / (1 - frac)
    comp1 = (all1 - frac * sel1) / (1 - frac)
    return {
        "all_step1": all0, "all_last": all1,
        "selected_step1": sel0, "selected_last": sel1,
        "complement_step1": comp0, "complement_last": comp1,
        "all_rel_drop": (all0 - all1) / all0,
        "selected_rel_drop": (sel0 - sel1) / sel0,
        "complement_rel_drop": (comp0 - comp1) / comp0,
        "frac_selected": frac,
        "n_selected": int(r0["n_positions_selected"]),
        "n_positions": int(n_all),
    }


def arm_metrics(path):
    r0, r1 = load_metrics(path)
    return {
        "metrics": str(path),
        "steps": len([json.loads(line) for line in open(path)]),
        "step1": {"rkl": r0["mean_rkl_all"], "fkl": r0["mean_fkl_all"]},
        "last": {"rkl": r1["mean_rkl_all"], "fkl": r1["mean_fkl_all"]},
        "rkl": decomp(r0, r1, "rkl"),
        "fkl": decomp(r0, r1, "fkl"),
    }


def fmt_group_row(label, s):
    return (f"| {label} | {s['n']:,} | {s['rkl_base']:.4f} | "
            f"{s['rkl_model']:.4f} | {pct(s['rkl_reduction'])} | "
            f"{s['fkl_base']:.4f} | {s['fkl_model']:.4f} | "
            f"{pct(s['fkl_reduction'])} |")


def fmt_contrib_row(label, s):
    return (f"| {label} | {s['n']:,} | {pct(s['rkl_reduction'])} | "
            f"{100 * s['rkl_contrib_share']:.1f}% | "
            f"{pct(s['fkl_reduction'])} | "
            f"{100 * s['fkl_contrib_share']:.1f}% |")


def fmt_heldout_rows(models, names):
    lines = []
    for name in names:
        rec = models[name]
        lines.append(
            f"| {name} | {rec['rkl']:.5f} | "
            f"{pct(rec.get('rkl_reduction', 0))} | "
            f"{rec['fkl']:.5f} | "
            f"{pct(rec.get('fkl_reduction', 0))} | "
            f"{rec.get('n_positions', '')} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--position-kl", required=True)
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--full-metrics", required=True)
    ap.add_argument("--partial-metrics", required=True)
    ap.add_argument("--repl64", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--full-name", default="full")
    ap.add_argument("--partial-name", default="partial")
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    d = np.load(args.position_kl)
    traj, pos = d["traj"], d["pos"]
    pz = np.load(args.positions_npz)
    if not (np.array_equal(traj, pz["traj"])
            and np.array_equal(pos, pz["pos"])):
        raise SystemExit("position-kl npz is not aligned with positions npz")
    high = pz["broad_broad"].astype(bool)
    part = pz["broad_broad_3600"].astype(bool)
    rkl1 = pz["rkl1"].astype(np.float64)
    if (part & ~high).any():
        raise SystemExit("partial mask is not a subset of high mask")
    high_unsel = high & ~part
    outside = ~high
    n = len(high)

    base_r = d[f"rkl_{args.base_name}"].astype(np.float64)
    base_f = d[f"fkl_{args.base_name}"].astype(np.float64)
    models = {
        "full": {
            "rkl": d[f"rkl_{args.full_name}"].astype(np.float64),
            "fkl": d[f"fkl_{args.full_name}"].astype(np.float64),
        },
        "partial": {
            "rkl": d[f"rkl_{args.partial_name}"].astype(np.float64),
            "fkl": d[f"fkl_{args.partial_name}"].astype(np.float64),
        },
    }

    all_mask = np.ones(n, dtype=bool)
    groups = {
        "high_all": ("高集全部（H）", high),
        "partial_sel": ("部分选中（P）", part),
        "high_unsel": ("高集未选（H\\P）", high_unsel),
        "outside": ("高集之外（pool\\H）", outside),
        "all": ("全池", all_mask),
    }
    arm_groups = {
        "full": ["high_all", "outside", "all"],
        "partial": ["partial_sel", "high_unsel", "outside", "all"],
    }

    matched_keys = ["partial_sel", "high_unsel", "high_all", "outside", "all"]
    stats = {"full": {}, "partial": {}}
    matched = {"full": {}, "partial": {}}
    for arm, m in models.items():
        gr = float((base_r - m["rkl"]).sum())
        gf = float((base_f - m["fkl"]).sum())
        for key in arm_groups[arm]:
            label, mask = groups[key]
            s = group_stats(base_r, m["rkl"], base_f, m["fkl"], mask, gr, gf)
            s["label"] = label
            stats[arm][key] = s
        for key in matched_keys:
            label, mask = groups[key]
            s = group_stats(base_r, m["rkl"], base_f, m["fkl"], mask, gr, gf)
            s["label"] = label
            matched[arm][key] = s

    # RKL-band spillover on high-unselected and outside, both arms.
    bands = {}
    for key in ("high_unsel", "outside"):
        gmask = groups[key][1]
        bands[key] = {}
        for bname, lo, hi in RKL_BANDS:
            bmask = gmask & (rkl1 > lo) & (rkl1 <= hi)
            bands[key][bname] = {}
            for arm, m in models.items():
                gr = float((base_r - m["rkl"]).sum())
                gf = float((base_f - m["fkl"]).sum())
                bands[key][bname][arm] = group_stats(
                    base_r, m["rkl"], base_f, m["fkl"], bmask, gr, gf)

    arm_m = {
        "full": arm_metrics(args.full_metrics),
        "partial": arm_metrics(args.partial_metrics),
    }
    repl = json.load(open(args.repl64))
    teach = json.load(open(args.teacher_eval))

    # Sanity check: base per-position eval vs training metrics step 1.
    validation = {}
    for arm in ("full", "partial"):
        r0 = arm_m[arm]["step1"]
        validation[arm] = {
            "metrics_step1_rkl_all": r0["rkl"],
            "eval_base_rkl_all": float(base_r.mean()),
            "metrics_step1_fkl_all": r0["fkl"],
            "eval_base_fkl_all": float(base_f.mean()),
            "rkl_rel_diff": (float(base_r.mean()) - r0["rkl"]) / r0["rkl"],
            "fkl_rel_diff": (float(base_f.mean()) - r0["fkl"]) / r0["fkl"],
        }

    region = {
        "definition": ("broad_broad: H_S>=0.5, H_T>=0.5, RKL1>0.2 "
                       "(top-60 union entropies)"),
        "n_pool": n,
        "n_high": int(high.sum()),
        "frac_high": float(high.mean()),
        "n_partial": int(part.sum()),
        "frac_partial": float(part.mean()),
        "n_high_unselected": int(high_unsel.sum()),
        "n_outside": int(outside.sum()),
        "high_rkl1_mean": float(rkl1[high].mean()),
        "high_rkl1_median": float(np.median(rkl1[high])),
        "high_rkl_share": float(rkl1[high].sum() / rkl1.sum()),
        "partial_rkl1_mean": float(rkl1[part].mean()),
        "partial_rkl1_median": float(np.median(rkl1[part])),
        "high_unselected_rkl1_mean": float(rkl1[high_unsel].mean()),
    }

    out = {
        "protocol": {
            "steps": 200,
            "lr": 3e-06,
            "loss": "rkl",
            "batch_size": 64,
            "seed": 0,
            "base_model": "/root/autodl-tmp/models/models/Qwen3-1.7B",
            "teacher_model": "/root/autodl-tmp/models/models/"
                              "Qwen3-4B-Instruct-2507",
            "full_arm": "RKL on all high-set positions",
            "partial_arm": ("RKL on stratified random 3,600/8,976 "
                            "high-set positions (seed 0)"),
            "benchmark_eval": "not run; checkpoint weights kept",
        },
        "region": region,
        "train_metrics": arm_m,
        "group_stats": stats,
        "matched_groups": matched,
        "band_stats": bands,
        "validation": validation,
        "heldout_repl64": repl,
        "heldout_teacher_eval": teach,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    # ---------------- markdown report ----------------
    L = []
    L += [
        "# 高教师熵 + 高学生熵 + 大 RKL 位置：全覆盖 RKL vs 部分覆盖 RKL",
        "",
        "两个 arm 均从 Qwen3-1.7B 出发、只在高集位置做 RKL"
        "（full：全部 H；partial：H 的分层随机子集 P），"
        "200 步，lr=3e-6，batch=64，seed=0。",
        "",
        "## 0. 区域与预算",
        "",
        "区域 H = `broad_broad`：",
        "H_S≥0.5、H_T≥0.5（top-60 union 熵）、RKL₁>0.2。",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 训练池位置数 | {n:,} |",
        f"| H 位置数 / 占比 | {int(high.sum()):,} / "
        f"{100 * high.mean():.2f}% |",
        f"| H 的 RKL₁ 均值 / 中位数 | {rkl1[high].mean():.3f} / "
        f"{np.median(rkl1[high]):.3f} |",
        f"| H 占全池 RKL 份额 | {100 * rkl1[high].sum() / rkl1.sum():.1f}% |",
        f"| full arm：H 全部 | {int(high.sum()):,} |",
        f"| partial arm：分层随机子集 | {int(part.sum()):,} "
        f"({100 * part.mean():.2f}%) |",
        f"| H\\P（partial 未选中的高集位置） | "
        f"{int(high_unsel.sum()):,} |",
        f"| pool\\H（高集之外） | {int(outside.sum()):,} |",
        "",
        "## 摘要",
        "",
        f"- 两者都训练的 P（{int(part.sum()):,}）：full RKL "
        f"{pct(matched['full']['partial_sel']['rkl_reduction'])} / "
        f"FKL {pct(matched['full']['partial_sel']['fkl_reduction'])}；"
        f"partial RKL "
        f"{pct(matched['partial']['partial_sel']['rkl_reduction'])} / "
        f"FKL {pct(matched['partial']['partial_sel']['fkl_reduction'])}。",
        f"- 只有 full 训练的 H\\P（{int(high_unsel.sum()):,}）：full RKL "
        f"{pct(matched['full']['high_unsel']['rkl_reduction'])} / "
        f"FKL {pct(matched['full']['high_unsel']['fkl_reduction'])}；"
        f"partial 外溢 RKL "
        f"{pct(matched['partial']['high_unsel']['rkl_reduction'])} / "
        f"FKL {pct(matched['partial']['high_unsel']['fkl_reduction'])}。",
        f"- 两者都未训练的高集之外（{int(outside.sum()):,}）：full RKL "
        f"{pct(matched['full']['outside']['rkl_reduction'])} / "
        f"FKL {pct(matched['full']['outside']['fkl_reduction'])}；"
        f"partial RKL "
        f"{pct(matched['partial']['outside']['rkl_reduction'])} / "
        f"FKL {pct(matched['partial']['outside']['fkl_reduction'])}。",
        f"- held-out repl64：full RKL "
        f"{pct(repl['models']['full'].get('rkl_reduction', 0))} / FKL "
        f"{pct(repl['models']['full'].get('fkl_reduction', 0))}；"
        f"partial RKL "
        f"{pct(repl['models']['partial'].get('rkl_reduction', 0))} / FKL "
        f"{pct(repl['models']['partial'].get('fkl_reduction', 0))}。",
        f"- held-out teacher-eval：full RKL "
        f"{pct(teach['models']['full'].get('rkl_reduction', 0))} / FKL "
        f"{pct(teach['models']['full'].get('fkl_reduction', 0))}；"
        f"partial RKL "
        f"{pct(teach['models']['partial'].get('rkl_reduction', 0))} / FKL "
        f"{pct(teach['models']['partial'].get('fkl_reduction', 0))}。",
        "",
        "## 1. 训练池：选中 / 补集 / 全局（训练日志）",
        "",
        "| arm | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | 补集 FKL | 全局 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full", "partial"):
        r, f = arm_m[arm]["rkl"], arm_m[arm]["fkl"]
        L.append(
            f"| {arm} | {pct(r['selected_rel_drop'])} | "
            f"{pct(r['complement_rel_drop'])} | {pct(r['all_rel_drop'])} | "
            f"{pct(f['selected_rel_drop'])} | "
            f"{pct(f['complement_rel_drop'])} | {pct(f['all_rel_drop'])} |")

    L += [
        "",
        "## 2. 训练池：按位置分组（逐位置全词表 RKL/FKL）",
        "",
        "| arm | 分组 | n | base RKL | model RKL | RKL 降幅 | "
        "base FKL | model FKL | FKL 降幅 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full", "partial"):
        for key in arm_groups[arm]:
            L.append(fmt_group_row(
                f"{arm} / {stats[arm][key]['label']}", stats[arm][key]))
    L += [
        "",
        "各分组对全局绝对降幅的贡献份额：",
        "",
        "| arm | 分组 | n | RKL 降幅 | RKL 贡献 | FKL 降幅 | FKL 贡献 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full", "partial"):
        for key in arm_groups[arm]:
            L.append(fmt_contrib_row(
                f"{arm} / {stats[arm][key]['label']}", stats[arm][key]))

    L += [
        "",
        "## 2b. 同一分组上 full vs partial（降幅差 = full − partial，百分点）",
        "",
        "| 分组 | n | full RKL | partial RKL | ΔRKL | full FKL | "
        "partial FKL | ΔFKL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in matched_keys:
        f = matched["full"][key]
        p = matched["partial"][key]
        L.append(
            f"| {groups[key][0]} | {f['n']:,} | "
            f"{pct(f['rkl_reduction'])} | {pct(p['rkl_reduction'])} | "
            f"{100 * (f['rkl_reduction'] - p['rkl_reduction']):+.1f}pp | "
            f"{pct(f['fkl_reduction'])} | {pct(p['fkl_reduction'])} | "
            f"{100 * (f['fkl_reduction'] - p['fkl_reduction']):+.1f}pp |")

    L += [
        "",
        "## 3. H\\P 按 base RKL 分档：full 训练 vs partial 外溢",
        "",
        "| RKL₁ 区间 | n | full RKL | partial RKL | full FKL | partial FKL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, _, _ in RKL_BANDS:
        sf = bands["high_unsel"][bname]["full"]
        sp = bands["high_unsel"][bname]["partial"]
        if sf["n"] == 0:
            continue
        L.append(
            f"| {bname} | {sf['n']:,} | {pct(sf['rkl_reduction'])} | "
            f"{pct(sp['rkl_reduction'])} | {pct(sf['fkl_reduction'])} | "
            f"{pct(sp['fkl_reduction'])} |")

    L += [
        "",
        "## 4. 高集之外的位置：full vs partial",
        "",
        "| 分组 | n | base RKL | RKL 降幅 | base FKL | FKL 降幅 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full", "partial"):
        s = stats[arm]["outside"]
        L.append(
            f"| {arm} | {s['n']:,} | {s['rkl_base']:.4f} | "
            f"{pct(s['rkl_reduction'])} | {s['fkl_base']:.4f} | "
            f"{pct(s['fkl_reduction'])} |")

    L += [
        "",
        "## 5. held-out：未进入训练的 64 条固定轨迹",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(repl["models"], ["base", "full", "partial"])
    L += [
        "",
        "## 6. held-out：教师在 aime24/aime25/amc23 上生成的轨迹",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(teach["models"], ["base", "full", "partial"])
    L += ["", "### 分 benchmark", ""]
    for name in ("base", "full", "partial"):
        rec = teach["models"][name]
        L += [f"**{name}**", "",
              "| bench | RKL | RKL red | FKL | FKL red | n |",
              "|---|---:|---:|---:|---:|---:|"]
        for b, dd in rec.get("by_bench", {}).items():
            L.append(
                f"| {b} | {dd['rkl']:.5f} | "
                f"{pct(dd.get('rkl_reduction', 0))} | "
                f"{dd['fkl']:.5f} | "
                f"{pct(dd.get('fkl_reduction', 0))} | "
                f"{dd.get('n_positions', '')} |")
        L.append("")

    def delta_pp(key):
        f = matched["full"][key]
        p = matched["partial"][key]
        return (100 * (f["rkl_reduction"] - p["rkl_reduction"]),
                100 * (f["fkl_reduction"] - p["fkl_reduction"]))

    d_p = delta_pp("partial_sel")
    d_u = delta_pp("high_unsel")
    d_o = delta_pp("outside")
    rh = (100 * (repl["models"]["full"].get("rkl_reduction", 0)
                 - repl["models"]["partial"].get("rkl_reduction", 0)),
          100 * (repl["models"]["full"].get("fkl_reduction", 0)
                 - repl["models"]["partial"].get("fkl_reduction", 0)))
    th = (100 * (teach["models"]["full"].get("rkl_reduction", 0)
                 - teach["models"]["partial"].get("rkl_reduction", 0)),
          100 * (teach["models"]["full"].get("fkl_reduction", 0)
                 - teach["models"]["partial"].get("fkl_reduction", 0)))

    L += [
        "## 7. 要点（full − partial，百分点）",
        "",
        f"- P（两者都训练）：ΔRKL {d_p[0]:+.1f}pp，ΔFKL {d_p[1]:+.1f}pp；",
        f"- H\\P（只有 full 训练）：ΔRKL {d_u[0]:+.1f}pp，"
        f"ΔFKL {d_u[1]:+.1f}pp；",
        f"- 高集之外（两者都未训练）：ΔRKL {d_o[0]:+.1f}pp，"
        f"ΔFKL {d_o[1]:+.1f}pp；",
        f"- held-out repl64：ΔRKL {rh[0]:+.1f}pp，ΔFKL {rh[1]:+.1f}pp；",
        f"- held-out teacher-eval：ΔRKL {th[0]:+.1f}pp，"
        f"ΔFKL {th[1]:+.1f}pp。",
        "",
        "## 8. 校验",
        "",
        "逐位置 base 均值 vs 训练日志 step 1：",
        "",
        f"- RKL: eval {base_r.mean():.6f} vs metrics "
        f"{arm_m['full']['step1']['rkl']:.6f} "
        f"({100 * validation['full']['rkl_rel_diff']:+.3f}%)",
        f"- FKL: eval {base_f.mean():.6f} vs metrics "
        f"{arm_m['full']['step1']['fkl']:.6f} "
        f"({100 * validation['full']['fkl_rel_diff']:+.3f}%)",
        "",
        "> 训练日志最后一行记录的是第 200 步更新前的指标，"
        "而 checkpoint 已更新 200 次，故 selected 数值可能有极小差异。",
        "",
        "## 9. 产物",
        "",
        f"- `{args.position_kl}`",
        "- `eval/pool_position_kl.summary.json`",
        "- `eval/holdout_repl64.json`",
        "- `eval/teacher_eval_kl.json`",
        f"- `{args.full_metrics}`",
        f"- `{args.partial_metrics}`",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(json.dumps({
        "region": region,
        "group_stats": stats,
        "bands": bands,
        "validation": validation,
        "heldout_repl64": {
            k: {kk: v.get(kk) for kk in
                ("rkl", "rkl_reduction", "fkl", "fkl_reduction")}
            for k, v in repl["models"].items()},
        "heldout_teacher_eval": {
            k: {kk: v.get(kk) for kk in
                ("rkl", "rkl_reduction", "fkl", "fkl_reduction")}
            for k, v in teach["models"].items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
