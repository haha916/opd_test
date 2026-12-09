#!/usr/bin/env python
"""Compare two full-coverage RKL arms with different entropy thresholds.

H (broad_broad): H_S>=0.5, H_T>=0.5, RKL1>0.2, n=8,976.
S (strict):      H_S>=1.0, H_T>=1.0, RKL1>0.2, n=4,480 (S subset H).

  - full05: RKL on all H
  - full10: RKL on S

The comparison isolates the effect of tightening the entropy threshold:
  S        : both arms train these positions
  H\\S     : only full05 trains these positions
  pool\\H  : neither arm trains these positions
plus held-out repl64 and teacher-generated benchmark trajectories.

Example:
  python -I scripts/analysis/analyze_highent_full_vs_full.py \
    --position-kl outputs/highent1_full_vs_full_20261127/eval/pool_position_kl.npz \
    --positions-npz outputs/highent1_20261127/positions.npz \
    --full05-metrics outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl \
    --full10-metrics /root/ckpts/highent1_full_rkl_lr3e6_20261127/train/metrics.jsonl \
    --repl64 outputs/highent1_full_vs_full_20261127/eval/holdout_repl64.json \
    --teacher-eval outputs/highent1_full_vs_full_20261127/eval/teacher_eval_kl.json \
    --out-dir outputs/highent1_full_vs_full_20261127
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
ENT_BANDS = [
    ("1.0-1.5", 1.0, 1.5),
    ("1.5-2", 1.5, 2.0),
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
    return {
        "n": n,
        "rkl_base": br, "rkl_model": mr,
        "rkl_reduction": (br - mr) / br if br else float("nan"),
        "rkl_abs_drop": br - mr,
        "fkl_base": bf, "fkl_model": mf,
        "fkl_reduction": (bf - mf) / bf if bf else float("nan"),
        "fkl_abs_drop": bf - mf,
        "rkl_contrib_share": (n * (br - mr) / global_rkl_drop
                              if global_rkl_drop else float("nan")),
        "fkl_contrib_share": (n * (bf - mf) / global_fkl_drop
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
    rows = [json.loads(line) for line in open(path)]
    r0, r1 = rows[0], rows[-1]
    return {
        "metrics": str(path),
        "steps": len(rows),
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


def fmt_matched_row(label, a, b):
    return (f"| {label} | {a['n']:,} | {pct(a['rkl_reduction'])} | "
            f"{pct(b['rkl_reduction'])} | "
            f"{100 * (b['rkl_reduction'] - a['rkl_reduction']):+.1f}pp | "
            f"{pct(a['fkl_reduction'])} | {pct(b['fkl_reduction'])} | "
            f"{100 * (b['fkl_reduction'] - a['fkl_reduction']):+.1f}pp |")


def fmt_band_row(label, n, a, b):
    return (f"| {label} | {n:,} | {pct(a['rkl_reduction'])} | "
            f"{pct(b['rkl_reduction'])} | {pct(a['fkl_reduction'])} | "
            f"{pct(b['fkl_reduction'])} |")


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
    ap.add_argument("--full05-metrics", required=True)
    ap.add_argument("--full10-metrics", required=True)
    ap.add_argument("--repl64", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--full05-name", default="full05")
    ap.add_argument("--full10-name", default="full10")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    d = np.load(args.position_kl)
    pz = np.load(args.positions_npz)
    if not (np.array_equal(d["traj"], pz["traj"])
            and np.array_equal(d["pos"], pz["pos"])):
        raise SystemExit("position-kl npz is not aligned with positions npz")
    high = pz["broad_broad"].astype(bool)
    strict = pz["high_entropy_1p0"].astype(bool)
    if (strict & ~high).any():
        raise SystemExit("strict mask is not a subset of broad_broad")
    high_only = high & ~strict
    outside = ~high
    hs = pz["hs"].astype(np.float64)
    ht = pz["ht"].astype(np.float64)
    hmin = np.minimum(hs, ht)
    rkl1 = pz["rkl1"].astype(np.float64)
    n = len(high)
    all_mask = np.ones(n, dtype=bool)

    base_r = d[f"rkl_{args.base_name}"].astype(np.float64)
    base_f = d[f"fkl_{args.base_name}"].astype(np.float64)
    arms = {
        "full05": {
            "rkl": d[f"rkl_{args.full05_name}"].astype(np.float64),
            "fkl": d[f"fkl_{args.full05_name}"].astype(np.float64),
            "selected": high,
        },
        "full10": {
            "rkl": d[f"rkl_{args.full10_name}"].astype(np.float64),
            "fkl": d[f"fkl_{args.full10_name}"].astype(np.float64),
            "selected": strict,
        },
    }
    groups = {
        "strict": ("S（H_S,H_T≥1.0）", strict),
        "high_only": ("H\\S（0.5≤熵<1.0）", high_only),
        "high": ("H（H_S,H_T≥0.5）", high),
        "outside": ("pool\\H", outside),
        "all": ("全池", all_mask),
    }
    arm_groups = {
        "full05": ["high", "outside", "all"],
        "full10": ["strict", "high_only", "outside", "all"],
    }

    stats = {"full05": {}, "full10": {}}
    matched = {"full05": {}, "full10": {}}
    for arm, m in arms.items():
        gr = float((base_r - m["rkl"]).sum())
        gf = float((base_f - m["fkl"]).sum())
        for key in arm_groups[arm]:
            label, mask = groups[key]
            s = group_stats(base_r, m["rkl"], base_f, m["fkl"], mask, gr, gf)
            s["label"] = label
            stats[arm][key] = s
        for key, (label, mask) in groups.items():
            s = group_stats(base_r, m["rkl"], base_f, m["fkl"], mask, gr, gf)
            s["label"] = label
            matched[arm][key] = s

    # Band tables.
    band_stats = {}
    for gkey in ("high_only", "strict"):
        gmask = groups[gkey][1]
        band_stats[gkey] = {"rkl": {}, "ent": {}}
        for bname, lo, hi in RKL_BANDS:
            bmask = gmask & (rkl1 > lo) & (rkl1 <= hi)
            band_stats[gkey]["rkl"][bname] = {}
            for arm, m in arms.items():
                gr = float((base_r - m["rkl"]).sum())
                gf = float((base_f - m["fkl"]).sum())
                band_stats[gkey]["rkl"][bname][arm] = group_stats(
                    base_r, m["rkl"], base_f, m["fkl"], bmask, gr, gf)
        for bname, lo, hi in ENT_BANDS:
            bmask = gmask & (hmin >= lo) & (hmin < hi)
            band_stats[gkey]["ent"][bname] = {}
            for arm, m in arms.items():
                gr = float((base_r - m["rkl"]).sum())
                gf = float((base_f - m["fkl"]).sum())
                band_stats[gkey]["ent"][bname][arm] = group_stats(
                    base_r, m["rkl"], base_f, m["fkl"], bmask, gr, gf)

    arm_m = {
        "full05": arm_metrics(args.full05_metrics),
        "full10": arm_metrics(args.full10_metrics),
    }
    repl = json.load(open(args.repl64))
    teach = json.load(open(args.teacher_eval))

    validation = {}
    for arm in ("full05", "full10"):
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
        "definition": ("H: H_S>=0.5, H_T>=0.5, RKL1>0.2; "
                       "S: H_S>=1.0, H_T>=1.0, RKL1>0.2"),
        "n_pool": n,
        "n_high": int(high.sum()),
        "frac_high": float(high.mean()),
        "n_strict": int(strict.sum()),
        "frac_strict": float(strict.mean()),
        "frac_strict_of_high": float(strict.sum() / high.sum()),
        "n_high_only": int(high_only.sum()),
        "n_outside": int(outside.sum()),
        "strict_hs_mean": float(hs[strict].mean()),
        "strict_ht_mean": float(ht[strict].mean()),
        "strict_rkl1_mean": float(rkl1[strict].mean()),
        "strict_rkl1_median": float(np.median(rkl1[strict])),
        "strict_rkl_share": float(rkl1[strict].sum() / rkl1.sum()),
        "high_rkl1_mean": float(rkl1[high].mean()),
        "high_only_rkl1_mean": float(rkl1[high_only].mean()),
        "strict_trajectories": int(np.unique(
            d["traj"][strict]).size),
    }

    out = {
        "protocol": {
            "steps": 200, "lr": 3e-06, "loss": "rkl",
            "batch_size": 64, "seed": 0,
            "base_model": "/root/autodl-tmp/models/models/Qwen3-1.7B",
            "teacher_model": "/root/autodl-tmp/models/models/"
                              "Qwen3-4B-Instruct-2507",
            "full05": "RKL on all H (8,976)",
            "full10": "RKL on S (4,480)",
            "benchmark_eval": "not run; checkpoint weights kept",
        },
        "region": region,
        "train_metrics": arm_m,
        "group_stats": stats,
        "matched_groups": matched,
        "band_stats": band_stats,
        "validation": validation,
        "heldout_repl64": repl,
        "heldout_teacher_eval": teach,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    # ---------------- report ----------------
    L = [
        "# 高熵位置 RKL 训练：熵阈值 0.5（full05）vs 1.0（full10）",
        "",
        "两个 arm 均从 Qwen3-1.7B 出发、只做 RKL，200 步，lr=3e-6，"
        "batch=64，seed=0。",
        "full05 训练 H（H_S,H_T≥0.5，RKL₁>0.2，8,976 位置）；"
        "full10 训练 H 中 H_S,H_T≥1.0 的子集 S（4,480 位置）。",
        "",
        "## 0. 区域",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 训练池位置数 | {n:,} |",
        f"| H：位置数 / 占比 | {int(high.sum()):,} / "
        f"{100 * high.mean():.2f}% |",
        f"| S：位置数 / 占 H / 占池 | {int(strict.sum()):,} / "
        f"{100 * strict.sum() / high.sum():.1f}% / "
        f"{100 * strict.mean():.2f}% |",
        f"| S 的 H_S / H_T 均值 | {hs[strict].mean():.3f} / "
        f"{ht[strict].mean():.3f} |",
        f"| S 的 RKL₁ 均值 / 中位数 | {rkl1[strict].mean():.3f} / "
        f"{np.median(rkl1[strict]):.3f} |",
        f"| S 占全池 RKL 份额 | "
        f"{100 * rkl1[strict].sum() / rkl1.sum():.1f}% |",
        f"| H\\S（full10 未训练的高集位置） | "
        f"{int(high_only.sum()):,} |",
        f"| pool\\H（两者都未训练） | {int(outside.sum()):,} |",
        "",
        "## 1. 训练池：选中 / 补集 / 全局（训练日志）",
        "",
        "| arm | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | "
        "补集 FKL | 全局 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("full05", "full10"):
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
    for arm in ("full05", "full10"):
        for key in arm_groups[arm]:
            L.append(fmt_group_row(
                f"{arm} / {stats[arm][key]['label']}", stats[arm][key]))

    L += [
        "",
        "## 2b. 同一分组上 full05 vs full10（Δ = full10 − full05）",
        "",
        "| 分组 | n | full05 RKL | full10 RKL | ΔRKL | full05 FKL | "
        "full10 FKL | ΔFKL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("strict", "high_only", "high", "outside", "all"):
        L.append(fmt_matched_row(
            groups[key][0], matched["full05"][key], matched["full10"][key]))

    L += [
        "",
        "## 3. H\\S（full05 训练、full10 未训练）按 RKL 分档",
        "",
        "| RKL₁ 区间 | n | full05 RKL | full10 RKL | full05 FKL | "
        "full10 FKL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, _, _ in RKL_BANDS:
        a = band_stats["high_only"]["rkl"][bname]["full05"]
        b = band_stats["high_only"]["rkl"][bname]["full10"]
        if a["n"] == 0:
            continue
        L.append(fmt_band_row(bname, a["n"], a, b))

    L += [
        "",
        "## 4. S（两者都训练）按最小熵 min(H_S,H_T) 分档",
        "",
        "| 熵区间 | n | full05 RKL | full10 RKL | full05 FKL | full10 FKL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, _, _ in ENT_BANDS:
        a = band_stats["strict"]["ent"][bname]["full05"]
        b = band_stats["strict"]["ent"][bname]["full10"]
        if a["n"] == 0:
            continue
        L.append(fmt_band_row(bname, a["n"], a, b))

    L += [
        "",
        "## 5. held-out：未进入训练的 64 条固定轨迹",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(repl["models"], ["base", "full05", "full10"])
    L += [
        "",
        "## 6. held-out：教师在 aime24/aime25/amc23 上生成的轨迹",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(teach["models"], ["base", "full05", "full10"])
    L += ["", "### 分 benchmark", ""]
    for name in ("base", "full05", "full10"):
        rec = teach["models"][name]
        L += [f"**{name}**", "",
              "| bench | RKL | RKL red | FKL | FKL red | n |",
              "|---|---:|---:|---:|---:|---:|"]
        for bn, dd in rec.get("by_bench", {}).items():
            L.append(
                f"| {bn} | {dd['rkl']:.5f} | "
                f"{pct(dd.get('rkl_reduction', 0))} | "
                f"{dd['fkl']:.5f} | "
                f"{pct(dd.get('fkl_reduction', 0))} | "
                f"{dd.get('n_positions', '')} |")
        L.append("")

    def delta(key):
        a, b = matched["full05"][key], matched["full10"][key]
        return (100 * (b["rkl_reduction"] - a["rkl_reduction"]),
                100 * (b["fkl_reduction"] - a["fkl_reduction"]))

    d_s, d_ho, d_h, d_o = (delta("strict"), delta("high_only"),
                           delta("high"), delta("outside"))
    rh = (100 * (repl["models"]["full10"].get("rkl_reduction", 0)
                 - repl["models"]["full05"].get("rkl_reduction", 0)),
          100 * (repl["models"]["full10"].get("fkl_reduction", 0)
                 - repl["models"]["full05"].get("fkl_reduction", 0)))
    th = (100 * (teach["models"]["full10"].get("rkl_reduction", 0)
                 - teach["models"]["full05"].get("rkl_reduction", 0)),
          100 * (teach["models"]["full10"].get("fkl_reduction", 0)
                 - teach["models"]["full05"].get("fkl_reduction", 0)))

    L += [
        "## 7. 要点（full10 − full05，百分点）",
        "",
        f"- S（两者都训练）：ΔRKL {d_s[0]:+.1f}pp，ΔFKL {d_s[1]:+.1f}pp；",
        f"- H\\S（只有 full05 训练）：ΔRKL {d_ho[0]:+.1f}pp，"
        f"ΔFKL {d_ho[1]:+.1f}pp；",
        f"- H 整体：ΔRKL {d_h[0]:+.1f}pp，ΔFKL {d_h[1]:+.1f}pp；",
        f"- pool\\H（两者都未训练）：ΔRKL {d_o[0]:+.1f}pp，"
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
        f"{arm_m['full05']['step1']['rkl']:.6f} "
        f"({100 * validation['full05']['rkl_rel_diff']:+.3f}%)",
        f"- FKL: eval {base_f.mean():.6f} vs metrics "
        f"{arm_m['full05']['step1']['fkl']:.6f} "
        f"({100 * validation['full05']['fkl_rel_diff']:+.3f}%)",
        "",
        "> 训练日志最后一行记录的是第 200 步更新前的指标，"
        "而 checkpoint 已更新 200 次，故数值可能有极小差异。",
        "",
        "## 9. 产物",
        "",
        f"- `{args.position_kl}`",
        "- `eval/pool_position_kl.summary.json`",
        "- `eval/holdout_repl64.json`",
        "- `eval/teacher_eval_kl.json`",
        f"- `{args.full05_metrics}`",
        f"- `{args.full10_metrics}`",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(json.dumps({
        "region": region,
        "group_stats": stats,
        "matched_groups": matched,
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
