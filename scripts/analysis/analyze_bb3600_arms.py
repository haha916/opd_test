#!/usr/bin/env python
"""Summarize one or more bb3600 arms (static mask) + held-outs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def decomp(r0, r1, key):
    n_all = r0["n_positions_all"]
    frac = r0["n_positions_selected"] / n_all
    all0, all1 = r0[f"mean_{key}_all"], r1[f"mean_{key}_all"]
    sel0, sel1 = r0[f"mean_{key}_selected"], r1[f"mean_{key}_selected"]
    comp0 = (all0 - frac * sel0) / (1 - frac)
    comp1 = (all1 - frac * sel1) / (1 - frac)
    gdrop = all0 - all1
    sdrop = frac * (sel0 - sel1)
    cdrop = (1 - frac) * (comp0 - comp1)
    return {
        "all_step1": all0, "all_step200": all1,
        "selected_step1": sel0, "selected_step200": sel1,
        "complement_step1": comp0, "complement_step200": comp1,
        "all_rel_drop": (all0 - all1) / all0,
        "selected_rel_drop": (sel0 - sel1) / sel0,
        "complement_rel_drop": (comp0 - comp1) / comp0,
        "selected_contribution_share": sdrop / gdrop if gdrop else float("nan"),
        "complement_contribution_share": cdrop / gdrop if gdrop else float("nan"),
        "frac_selected": frac,
        "n_selected": int(r0["n_positions_selected"]),
        "n_positions": int(n_all),
    }


def pct(x):
    return f"{100*x:+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True,
                    help="name=metrics.jsonl pairs")
    ap.add_argument("--repl64", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    arms = {}
    for spec in args.arms:
        name, path = spec.split("=", 1)
        rows = [json.loads(line) for line in open(path)]
        r0, r1 = rows[0], rows[-1]
        arms[name] = {
            "metrics": path,
            "rkl": decomp(r0, r1, "rkl"),
            "fkl": decomp(r0, r1, "fkl"),
        }

    repl = json.load(open(args.repl64))
    teach = json.load(open(args.teacher_eval))
    out = {"arms": arms, "heldout_repl64": repl, "heldout_teacher_eval": teach}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    lines = [
        "# bb3600（broad_broad 随机 4.1%）各 loss，lr=3e-6，200 步",
        "",
        "固定 mask：`outputs/shape_arms_20261116/positions_bb3600.npz` 的 "
        "`broad_broad_3600`（3,600 / 86,803 = 4.15%）。",
        "",
        "## 1. 训练池：选中 vs 补集",
        "",
        "| arm | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | 补集 FKL | 全局 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, t in arms.items():
        r, f = t["rkl"], t["fkl"]
        lines.append(
            f"| {arm} | {pct(r['selected_rel_drop'])} | "
            f"{pct(r['complement_rel_drop'])} | {pct(r['all_rel_drop'])} | "
            f"{pct(f['selected_rel_drop'])} | "
            f"{pct(f['complement_rel_drop'])} | {pct(f['all_rel_drop'])} |")
    lines += [
        "",
        "补集占全局降幅：",
        "",
        "| arm | RKL：选中/补集 | FKL：选中/补集 |",
        "|---|---:|---:|",
    ]
    for arm, t in arms.items():
        r, f = t["rkl"], t["fkl"]
        lines.append(
            f"| {arm} | {100*r['selected_contribution_share']:.1f}% / "
            f"{100*r['complement_contribution_share']:.1f}% | "
            f"{100*f['selected_contribution_share']:.1f}% / "
            f"{100*f['complement_contribution_share']:.1f}% |")

    for title, key in [("2. held-out：未进入训练的 64 条固定轨迹", "repl64"),
                       ("3. held-out：教师在评测集上生成的轨迹", "teacher_eval")]:
        d = repl if key == "repl64" else teach
        lines += ["", f"## {title}", "",
                  "| model | RKL | RKL red | FKL | FKL red | n |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, rec in d["models"].items():
            lines.append(
                f"| {name} | {rec['rkl']:.5f} | "
                f"{pct(rec.get('rkl_reduction', 0))} | "
                f"{rec['fkl']:.5f} | "
                f"{pct(rec.get('fkl_reduction', 0))} | "
                f"{rec.get('n_positions', '')} |")
    lines += ["", "## 4. 分 benchmark（teacher eval）", ""]
    for name, rec in teach["models"].items():
        lines += [f"**{name}**", "",
                  "| bench | RKL | RKL red | FKL | FKL red | n |",
                  "|---|---:|---:|---:|---:|---:|"]
        for b, d in rec.get("by_bench", {}).items():
            lines.append(
                f"| {b} | {d['rkl']:.5f} | {pct(d.get('rkl_reduction', 0))} | "
                f"{d['fkl']:.5f} | {pct(d.get('fkl_reduction', 0))} | "
                f"{d.get('n_positions', '')} |")
        lines.append("")
    (out_dir / "REPORT_zh.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "arms": {a: {"rkl": t["rkl"], "fkl": t["fkl"]}
                 for a, t in arms.items()},
        "repl64": repl["models"],
        "teacher_eval": teach["models"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
