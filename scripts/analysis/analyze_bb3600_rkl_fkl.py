#!/usr/bin/env python
"""Summarize the bb3600 RKL/FKL lr3e-6 runs: selected/complement and held-outs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path):
    rows = [json.loads(line) for line in open(path)]
    return rows[0], rows[-1]


def decomp(r0, r1, key):
    """Return selected/complement/global relative drops for rkl or fkl."""
    n_all = r0["n_positions_all"]
    frac = r0["n_positions_selected"] / n_all
    all0 = r0[f"mean_{key}_all"]
    all1 = r1[f"mean_{key}_all"]
    sel0 = r0[f"mean_{key}_selected"]
    sel1 = r1[f"mean_{key}_selected"]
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
        "global_drop": gdrop,
        "selected_contribution_share": sdrop / gdrop if gdrop else float("nan"),
        "complement_contribution_share": cdrop / gdrop if gdrop else float("nan"),
        "frac_selected": frac,
        "n_selected": int(r0["n_positions_selected"]),
        "n_positions": int(n_all),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rkl-metrics", required=True)
    ap.add_argument("--fkl-metrics", required=True)
    ap.add_argument("--repl64", required=True)
    ap.add_argument("--teacher-eval", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = {
        "protocol": {
            "mask": "broad_broad random 4.1% (bb3600, 3600 positions)",
            "steps": 200, "lr": 3e-6,
            "losses": ["rkl", "fkl"],
            "benchmark_eval": "not run (weights saved)",
        },
        "train": {},
        "heldout_repl64": json.load(open(args.repl64)),
        "heldout_teacher_eval": json.load(open(args.teacher_eval)),
    }
    for name, path in [("rkl", args.rkl_metrics), ("fkl", args.fkl_metrics)]:
        r0, r1 = load_metrics(path)
        out["train"][name] = {
            "metrics": str(path),
            "step1": {"rkl": r0["mean_rkl_all"], "fkl": r0["mean_fkl_all"]},
            "step200": {"rkl": r1["mean_rkl_all"], "fkl": r1["mean_fkl_all"]},
            "rkl": decomp(r0, r1, "rkl"),
            "fkl": decomp(r0, r1, "fkl"),
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    def fmt_pct(x):
        return f"{100*x:+.1f}%"

    def heldout_table(key):
        d = out[f"heldout_{key}"]
        lines = []
        if key == "repl64":
            lines += ["| model | RKL | RKL red | FKL | FKL red | n |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name, rec in d["models"].items():
                lines.append(
                    f"| {name} | {rec['rkl']:.5f} | "
                    f"{fmt_pct(rec.get('rkl_reduction', 0))} | "
                    f"{rec['fkl']:.5f} | "
                    f"{fmt_pct(rec.get('fkl_reduction', 0))} | "
                    f"{rec.get('n_positions', '')} |")
        else:
            lines += ["| model | RKL | RKL red | FKL | FKL red | n |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name, rec in d["models"].items():
                lines.append(
                    f"| {name} | {rec['rkl']:.5f} | "
                    f"{fmt_pct(rec.get('rkl_reduction', 0))} | "
                    f"{rec['fkl']:.5f} | "
                    f"{fmt_pct(rec.get('fkl_reduction', 0))} | "
                    f"{rec.get('n_positions', '')} |")
        return lines

    lines = [
        "# bb3600（broad_broad 随机 4.1%）RKL / FKL，lr=3e-6，200 步",
        "",
        "固定 mask：`outputs/shape_arms_20261116/positions_bb3600.npz` 的 "
        "`broad_broad_3600`（3,600 / 86,803 = 4.15%）。",
        "两个 arm 分别只做 RKL / FKL；权重保留在 "
        "`outputs/bb3600_{rkl,fkl}_lr3e6_20261126/train/step_0200`。",
        "没有跑 benchmark 评测。",
        "",
        "## 1. 训练池：选中 vs 补集",
        "",
        "| arm | 选中 RKL | 补集 RKL | 全局 RKL | 选中 FKL | 补集 FKL | 全局 FKL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ["rkl", "fkl"]:
        t = out["train"][arm]
        r, f = t["rkl"], t["fkl"]
        lines.append(
            f"| {arm} | {fmt_pct(r['selected_rel_drop'])} | "
            f"{fmt_pct(r['complement_rel_drop'])} | "
            f"{fmt_pct(r['all_rel_drop'])} | "
            f"{fmt_pct(f['selected_rel_drop'])} | "
            f"{fmt_pct(f['complement_rel_drop'])} | "
            f"{fmt_pct(f['all_rel_drop'])} |")
    lines += [
        "",
        "补集占全局降幅：",
        "",
        "| arm | RKL：选中/补集 | FKL：选中/补集 |",
        "|---|---:|---:|",
    ]
    for arm in ["rkl", "fkl"]:
        t = out["train"][arm]
        r, f = t["rkl"], t["fkl"]
        lines.append(
            f"| {arm} | {100*r['selected_contribution_share']:.1f}% / "
            f"{100*r['complement_contribution_share']:.1f}% | "
            f"{100*f['selected_contribution_share']:.1f}% / "
            f"{100*f['complement_contribution_share']:.1f}% |")
    lines += [
        "",
        "## 2. held-out：未进入训练的 64 条固定轨迹",
        "",
        *heldout_table("repl64"),
        "",
        "## 3. held-out：教师在评测集上生成的固定轨迹",
        "",
        *heldout_table("teacher_eval"),
        "",
        "### 分 benchmark",
        "",
    ]
    te = out["heldout_teacher_eval"]
    for arm, rec in te["models"].items():
        lines += [f"**{arm}**", "",
                  "| bench | RKL | RKL red | FKL | FKL red | n |",
                  "|---|---:|---:|---:|---:|---:|"]
        for b, d in rec.get("by_bench", {}).items():
            lines.append(
                f"| {b} | {d['rkl']:.5f} | "
                f"{fmt_pct(d.get('rkl_reduction', 0))} | "
                f"{d['fkl']:.5f} | "
                f"{fmt_pct(d.get('fkl_reduction', 0))} | "
                f"{d.get('n_positions', '')} |")
        lines.append("")
    lines += [
        "## 4. 产物",
        "",
        "- `summary.json`（本报告机器可读版）",
        "- `eval/holdout_repl64.json`",
        "- `eval/teacher_eval_kl.json`",
        "- `outputs/bb3600_rkl_lr3e6_20261126/train/step_0200`",
        "- `outputs/bb3600_fkl_lr3e6_20261126/train/step_0200`",
    ]
    (out_dir / "REPORT_zh.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "train": {a: {k: out["train"][a][k] for k in ("rkl", "fkl")}
                  for a in ("rkl", "fkl")},
        "heldout_repl64": out["heldout_repl64"]["models"],
        "heldout_teacher_eval": {
            k: {kk: v.get(kk) for kk in
                ("rkl", "rkl_reduction", "fkl", "fkl_reduction")}
            for k, v in out["heldout_teacher_eval"]["models"].items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
