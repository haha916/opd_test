#!/usr/bin/env python
"""Evaluate RKL training on H_S<1, H_T>1, RKL1>0.2 positions.

Target T: H_S<1, H_T>1, RKL1>0.2 (2,889 positions): the student is confident
while the teacher is uncertain and the two distributions diverge strongly.

The report asks:
  - RKL/FKL change on the selected positions;
  - RKL/FKL change on the non-selected positions, split by RKL>0.2 vs <=0.2
    and by the four entropy quadrants at 1.0;
  - held-out repl64 and teacher-generated benchmark trajectories.
full05 and full10 are evaluated in the same pass and shown as reference.

Example:
  python -I scripts/analysis/analyze_stu_low_tea_high.py \
    --position-kl outputs/stu_low_tea_high_vs_base_20261127/eval/pool_position_kl.npz \
    --positions-npz outputs/stu_low_tea_high_20261127/positions.npz \
    --new-metrics outputs/stu_low_tea_high_rkl_lr3e6_20261127/train/metrics.jsonl \
    --full05-metrics outputs/highbb_full_rkl_lr3e6_20261127/train/metrics.jsonl \
    --full10-metrics outputs/highent1_full_rkl_lr3e6_20261127/train/metrics.jsonl \
    --repl64 outputs/stu_low_tea_high_vs_base_20261127/eval/holdout_repl64.json \
    --teacher-eval outputs/stu_low_tea_high_vs_base_20261127/eval/teacher_eval_kl.json \
    --out-dir outputs/stu_low_tea_high_vs_base_20261127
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


def group_stats(rkl_base, rkl_model, fkl_base, fkl_model, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    br, mr = mean_or_nan(rkl_base[mask]), mean_or_nan(rkl_model[mask])
    bf, mf = mean_or_nan(fkl_base[mask]), mean_or_nan(fkl_model[mask])
    return {
        "n": n,
        "rkl_base": br, "rkl_model": mr,
        "rkl_reduction": (br - mr) / br if br else float("nan"),
        "fkl_base": bf, "fkl_model": mf,
        "fkl_reduction": (bf - mf) / bf if bf else float("nan"),
    }


def load_metrics_rows(path):
    return [json.loads(line) for line in open(path)]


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
    rows = load_metrics_rows(path)
    r0, r1 = rows[0], rows[-1]
    return {
        "metrics": str(path),
        "steps": len(rows),
        "step1": {"rkl": r0["mean_rkl_all"], "fkl": r0["mean_fkl_all"]},
        "last": {"rkl": r1["mean_rkl_all"], "fkl": r1["mean_fkl_all"]},
        "rkl": decomp(r0, r1, "rkl"),
        "fkl": decomp(r0, r1, "fkl"),
    }


def fmt_group_row(label, s, refs):
    cells = [f"| {label} ", f" {s['n']:,} ", f" {s['rkl_base']:.4f} ",
             f" {s['fkl_base']:.4f} ",
             f" {pct(s['rkl_reduction'])} ",
             f" {pct(s['fkl_reduction'])} "]
    for r in refs:
        cells += [f" {pct(r['rkl_reduction'])} ",
                  f" {pct(r['fkl_reduction'])} "]
    return "|".join(cells) + "|"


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
    ap.add_argument("--new-metrics", required=True)
    ap.add_argument("--full05-metrics", required=True)
    ap.add_argument("--full10-metrics", required=True)
    ap.add_argument("--repl64", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--new-name", default="new")
    ap.add_argument("--full05-name", default="full05")
    ap.add_argument("--full10-name", default="full10")
    ap.add_argument("--flag", default="hs_lt1_ht_gt1_rkl02")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    d = np.load(args.position_kl)
    pz = np.load(args.positions_npz)
    if not (np.array_equal(d["traj"], pz["traj"])
            and np.array_equal(d["pos"], pz["pos"])):
        raise SystemExit("position-kl npz is not aligned with positions npz")
    target = pz[args.flag].astype(bool)
    hs = pz["hs"].astype(np.float64)
    ht = pz["ht"].astype(np.float64)
    rkl1 = pz["rkl1"].astype(np.float64)
    broad = pz["broad_broad"].astype(bool)
    broad_sharp = pz["broad_sharp"].astype(bool)
    sharp_broad = pz["sharp_broad"].astype(bool)
    sharp_sharp = pz["sharp_sharp"].astype(bool)
    comp = ~target
    comp_hi = comp & (rkl1 > 0.2)
    q4_excl = (hs <= 1.0) & (ht >= 1.0) & ~target
    q1 = (hs > 1.0) & (ht < 1.0)
    q2 = (hs > 1.0) & (ht >= 1.0)
    q3 = (hs <= 1.0) & (ht < 1.0)
    bb_un = broad & ~target
    sb_un = sharp_broad & ~target
    bs_un = broad_sharp & ~target
    ss_un = sharp_sharp & ~target
    n = len(target)
    all_mask = np.ones(n, dtype=bool)

    base_r = d[f"rkl_{args.base_name}"].astype(np.float64)
    base_f = d[f"fkl_{args.base_name}"].astype(np.float64)
    arm_names = {
        "new": args.new_name,
        "full05": args.full05_name,
        "full10": args.full10_name,
    }
    arms = {}
    for short, name in arm_names.items():
        arms[short] = {
            "rkl": d[f"rkl_{name}"].astype(np.float64),
            "fkl": d[f"fkl_{name}"].astype(np.float64),
        }

    groups = {
        "target": ("T（选中：H_S<1, H_T>1, RKL>0.2）", target),
        "comp": ("补集（全部非选中）", comp),
        "comp_hi": ("补集 RKL>0.2", comp_hi),
        "q4_excl": ("补集 H_S≤1,H_T≥1（RKL≤0.2）", q4_excl),
        "q1": ("补集 H_S>1,H_T<1", q1),
        "q2": ("补集 H_S>1,H_T≥1", q2),
        "q3": ("补集 H_S≤1,H_T<1", q3),
        "bb_un": ("broad_broad \\ T", bb_un),
        "sb_un": ("sharp_broad \\ T", sb_un),
        "bs_un": ("broad_sharp \\ T", bs_un),
        "ss_un": ("sharp_sharp \\ T", ss_un),
        "all": ("全池", all_mask),
    }
    main_keys = ["target", "comp", "comp_hi", "all"]
    quad_keys = ["q4_excl", "q1", "q2", "q3"]
    shape_keys = ["bb_un", "sb_un", "bs_un", "ss_un"]

    stats = {arm: {} for arm in arms}
    for arm, m in arms.items():
        for key, (label, mask) in groups.items():
            s = group_stats(base_r, m["rkl"], base_f, m["fkl"], mask)
            s["label"] = label
            stats[arm][key] = s

    band_stats = {}
    for bname, lo, hi in RKL_BANDS:
        bmask = comp_hi & (rkl1 > lo) & (rkl1 <= hi)
        band_stats[bname] = {"n": int(bmask.sum())}
        for arm, m in arms.items():
            band_stats[bname][arm] = group_stats(
                base_r, m["rkl"], base_f, m["fkl"], bmask)

    arm_m = {
        "new": arm_metrics(args.new_metrics),
        "full05": arm_metrics(args.full05_metrics),
        "full10": arm_metrics(args.full10_metrics),
    }
    repl = json.load(open(args.repl64))
    teach = json.load(open(args.teacher_eval))

    validation = {}
    for arm in ("new", "full05", "full10"):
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
        "definition": "H_S<1.0, H_T>1.0, RKL1>0.2",
        "n_pool": n,
        "n_selected": int(target.sum()),
        "frac_pool": float(target.mean()),
        "hs_mean": float(hs[target].mean()),
        "ht_mean": float(ht[target].mean()),
        "rkl1_mean": float(rkl1[target].mean()),
        "rkl1_median": float(np.median(rkl1[target])),
        "rkl_share": float(rkl1[target].sum() / rkl1.sum()),
        "trajectories_with_any": int(np.unique(d["traj"][target]).size),
        "n_complement": int(comp.sum()),
        "n_complement_high_rkl": int(comp_hi.sum()),
        "n_complement_low_rkl": int((comp & ~comp_hi).sum()),
        "quadrants": {
            "hs_gt1_ht_lt1": int(q1.sum()),
            "hs_gt1_ht_ge1": int(q2.sum()),
            "hs_le1_ht_lt1": int(q3.sum()),
            "hs_le1_ht_ge1": int(((hs <= 1.0) & (ht >= 1.0)).sum()),
        },
        "overlap": {
            "broad_broad": int((target & broad).sum()),
            "sharp_broad": int((target & sharp_broad).sum()),
            "broad_sharp": int((target & broad_sharp).sum()),
            "sharp_sharp": int((target & sharp_sharp).sum()),
        },
    }

    out = {
        "protocol": {
            "steps": 200, "lr": 3e-06, "loss": "rkl",
            "batch_size": 64, "seed": 0,
            "base_model": "/root/autodl-tmp/models/models/Qwen3-1.7B",
            "teacher_model": "/root/autodl-tmp/models/models/"
                              "Qwen3-4B-Instruct-2507",
            "new_arm": "RKL on H_S<1, H_T>1, RKL1>0.2",
            "reference_arms": ["full05", "full10"],
            "benchmark_eval": "not run; checkpoint weights kept",
        },
        "region": region,
        "train_metrics": arm_m,
        "group_stats": stats,
        "band_stats": band_stats,
        "validation": validation,
        "heldout_repl64": repl,
        "heldout_teacher_eval": teach,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    L = [
        "# 学生低熵 / 教师高熵 / 大 RKL 位置：RKL 训练",
        "",
        "目标区域 T：H_S<1.0、H_T>1.0、RKL₁>0.2，共 2,889 个位置。"
        "只在这些位置做 RKL，200 步，lr=3e-6，batch=64，seed=0。",
        "参考 arm：full05（broad_broad，8,976）、full10（H_S,H_T≥1，4,480）。",
        "",
        "## 0. 区域",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 训练池位置数 | {n:,} |",
        f"| T 位置数 / 占池 | {int(target.sum()):,} / "
        f"{100 * target.mean():.2f}% |",
        f"| T 的 H_S / H_T 均值 | {hs[target].mean():.3f} / "
        f"{ht[target].mean():.3f} |",
        f"| T 的 RKL₁ 均值 / 中位数 | {rkl1[target].mean():.3f} / "
        f"{np.median(rkl1[target]):.3f} |",
        f"| T 占全池 RKL 份额 | "
        f"{100 * rkl1[target].sum() / rkl1.sum():.1f}% |",
        f"| T 覆盖轨迹数 | {np.unique(d['traj'][target]).size}/64 |",
        f"| 非选中补集 | {int(comp.sum()):,} |",
        f"| 补集 RKL>0.2 / RKL≤0.2 | {int(comp_hi.sum()):,} / "
        f"{int((comp & ~comp_hi).sum()):,} |",
        f"| 与 broad_broad / sharp_broad 重叠 | "
        f"{int((target & broad).sum()):,} / "
        f"{int((target & sharp_broad).sum()):,} |",
        "",
        "## 1. 训练池：选中 / 补集 / 全局（训练日志）",
        "",
        "| arm | 选中 n | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | "
        "补集 FKL | 全局 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in [("new", "new（T）"), ("full05", "full05"),
                       ("full10", "full10")]:
        r, f = arm_m[arm]["rkl"], arm_m[arm]["fkl"]
        L.append(
            f"| {label} | {r['n_selected']:,} | "
            f"{pct(r['selected_rel_drop'])} | "
            f"{pct(r['complement_rel_drop'])} | {pct(r['all_rel_drop'])} | "
            f"{pct(f['selected_rel_drop'])} | "
            f"{pct(f['complement_rel_drop'])} | {pct(f['all_rel_drop'])} |")

    def group_table(title, keys):
        lines = [
            "",
            f"### {title}",
            "",
            "| 分组 | n | base RKL | base FKL | new RKL | new FKL | "
            "full05 RKL | full05 FKL | full10 RKL | full10 FKL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key in keys:
            s = stats["new"][key]
            lines.append(fmt_group_row(
                s["label"], s,
                [stats["full05"][key], stats["full10"][key]]))
        return lines

    L += ["", "## 2. 训练池：逐位置全词表 RKL/FKL（降幅相对 base）"]
    L += group_table("2a. 选中与补集总体", main_keys)
    L += group_table("2b. 补集按熵象限（阈值 1.0）", quad_keys)
    L += group_table("2c. 与其他 shape 区域的关系", shape_keys)

    L += [
        "",
        "## 3. 补集 RKL>0.2 位置按 RKL 分档（new vs 参考）",
        "",
        "| RKL₁ 区间 | n | new RKL | new FKL | full05 RKL | full05 FKL | "
        "full10 RKL | full10 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bname, _, _ in RKL_BANDS:
        b = band_stats[bname]
        if b["n"] == 0:
            continue
        L.append(
            f"| {bname} | {b['n']:,} | "
            f"{pct(b['new']['rkl_reduction'])} | "
            f"{pct(b['new']['fkl_reduction'])} | "
            f"{pct(b['full05']['rkl_reduction'])} | "
            f"{pct(b['full05']['fkl_reduction'])} | "
            f"{pct(b['full10']['rkl_reduction'])} | "
            f"{pct(b['full10']['fkl_reduction'])} |")

    L += [
        "",
        "## 4. held-out：未进入训练的 64 条固定轨迹",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(repl["models"], ["base", "new", "full05", "full10"])
    L += [
        "",
        "## 5. held-out：教师生成 aime24/aime25/amc23",
        "",
        "| model | RKL | RKL red | FKL | FKL red | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    L += fmt_heldout_rows(teach["models"], ["base", "new", "full05", "full10"])
    L += ["", "### 分 benchmark（降幅）", "",
          "| bench | new RKL | new FKL | full05 RKL | full05 FKL | "
          "full10 RKL | full10 FKL |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    benches = sorted(teach["models"]["new"].get("by_bench", {}))
    for b in benches:
        cells = [f"| {b} "]
        for arm in ("new", "full05", "full10"):
            dd = teach["models"][arm]["by_bench"][b]
            cells += [f" {pct(dd.get('rkl_reduction', 0))} ",
                      f" {pct(dd.get('fkl_reduction', 0))} "]
        L.append("|".join(cells) + "|")

    s_t = stats["new"]["target"]
    s_c = stats["new"]["comp"]
    s_ch = stats["new"]["comp_hi"]
    comp_lo = comp & ~comp_hi
    s_clo = group_stats(base_r, arms["new"]["rkl"], base_f,
                        arms["new"]["fkl"], comp_lo)
    re_new = repl["models"]["new"]
    te_new = teach["models"]["new"]

    L += [
        "## 6. 要点",
        "",
        f"- 选中 T：new RKL {pct(s_t['rkl_reduction'])}，"
        f"FKL {pct(s_t['fkl_reduction'])}"
        f"（{s_t['n']:,} 位置）。",
        f"- 非选中补集：new RKL {pct(s_c['rkl_reduction'])}，"
        f"FKL {pct(s_c['fkl_reduction'])}"
        f"（{s_c['n']:,} 位置）。",
        f"  - 其中 RKL>0.2 的 {s_ch['n']:,} 个位置：RKL "
        f"{pct(s_ch['rkl_reduction'])}，FKL {pct(s_ch['fkl_reduction'])}。",
        f"  - 其中 RKL≤0.2 的 {s_clo['n']:,} 个位置：RKL "
        f"{pct(s_clo['rkl_reduction'])}，FKL {pct(s_clo['fkl_reduction'])}。",
        f"- held-out repl64：new RKL "
        f"{pct(re_new.get('rkl_reduction', 0))}，FKL "
        f"{pct(re_new.get('fkl_reduction', 0))}；"
        f"full05 RKL {pct(repl['models']['full05'].get('rkl_reduction', 0))} / "
        f"FKL {pct(repl['models']['full05'].get('fkl_reduction', 0))}；"
        f"full10 RKL {pct(repl['models']['full10'].get('rkl_reduction', 0))} / "
        f"FKL {pct(repl['models']['full10'].get('fkl_reduction', 0))}。",
        f"- held-out teacher-eval：new RKL "
        f"{pct(te_new.get('rkl_reduction', 0))}，FKL "
        f"{pct(te_new.get('fkl_reduction', 0))}；"
        f"full05 RKL {pct(teach['models']['full05'].get('rkl_reduction', 0))} / "
        f"FKL {pct(teach['models']['full05'].get('fkl_reduction', 0))}；"
        f"full10 RKL {pct(teach['models']['full10'].get('rkl_reduction', 0))} / "
        f"FKL {pct(teach['models']['full10'].get('fkl_reduction', 0))}。",
        "",
        "## 7. 校验",
        "",
        f"- base eval RKL {base_r.mean():.6f} vs metrics step1 "
        f"{arm_m['new']['step1']['rkl']:.6f} "
        f"({100 * validation['new']['rkl_rel_diff']:+.3f}%)",
        f"- base eval FKL {base_f.mean():.6f} vs metrics step1 "
        f"{arm_m['new']['step1']['fkl']:.6f} "
        f"({100 * validation['new']['fkl_rel_diff']:+.3f}%)",
        "",
        "> 训练日志最后一行记录的是第 200 步更新前的指标，"
        "而 checkpoint 已更新 200 次。",
        "",
        "## 8. 产物",
        "",
        f"- `{args.position_kl}`",
        "- `eval/pool_position_kl.summary.json`",
        "- `eval/holdout_repl64.json`",
        "- `eval/teacher_eval_kl.json`",
        f"- `{args.new_metrics}`",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")
    print(json.dumps({
        "region": region,
        "group_stats": stats,
        "band_stats": band_stats,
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
