#!/usr/bin/env python
"""New-vs-old heldout comparison table for the surviving arms
(mass_select_20261205 3 arms + traj_run_sumrf sum_rkl_fkl retrain).

Reads from --eval-dir:
  holdout_repl64.json        old, query-contaminated (same 16 training queries)
  holdout_restdisjoint.json  NEW clean: 16 unseen train_rest queries
  bench_student_kl.json      NEW clean: aime24/25+amc23 questions, base rollouts
  holdout_restdisjoint_sumrf_snaps.json  (optional) retrain snapshots 50/100/150
  teacher_eval_kl.json       (optional) old teacher-trajectory track, context

Writes holdout_disjoint_summary.md with old vs new side by side.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ["mass_hi_rkl", "mass_hi_fkl", "mass_lo_fkl", "sumrf"]
# old files store the sum arm under its original name; mass_lo_rkl weights are
# gone but its old numbers stay as context
OLD_ARMS = ["mass_hi_rkl", "mass_hi_fkl", "mass_lo_rkl", "mass_lo_fkl", "sumrf"]
OLD_KEY_MAP = {"sumrf": "sum_rkl_fkl"}
ARM_LABELS = {
    "mass_hi_rkl": "mass_hi_rkl（高冲突质量选位+RKL）",
    "mass_hi_fkl": "mass_hi_fkl（高质量选位+FKL）",
    "mass_lo_rkl": "mass_lo_rkl（低质量选位+RKL，权重已删）",
    "mass_lo_fkl": "mass_lo_fkl（低质量选位+FKL）",
    "sumrf": "sumrf（sum_rkl_fkl 复训 step_0200）",
}


def load(path):
    p = Path(path)
    return json.load(open(p)) if p.exists() else None


def pct(v):
    return "—" if v is None else f"{v * 100:+.1f}%"


def series(doc, use_jsd, old_keys=False):
    out = {}
    if not doc:
        return out
    for name, rec in doc["models"].items():
        if old_keys:
            name = next((k for k, v in OLD_KEY_MAP.items() if v == name), name)
        entry = {"rkl_reduction": rec.get("rkl_reduction"),
                 "fkl_reduction": rec.get("fkl_reduction")}
        if use_jsd:
            entry["jsd_reduction"] = rec.get("jsd_reduction")
        out[name] = entry
    return out


def hdr(meta):
    if not meta:
        return "（缺文件）"
    if isinstance(meta, str):
        return meta
    h = meta.get("heldout") or meta.get("data", {})
    if isinstance(h, str):
        return h
    n_t = h.get("n_traj")
    n_p = h.get("n_positions")
    return f"{h.get('selected', '')} · {n_t} traj · {n_p:,} pos" if n_t else str(h)


def table(rows, cols, title):
    head = "| arm | " + " | ".join(c for c, _ in cols) + " |"
    sep = "|---|" + "---:|" * len(cols)
    lines = [f"### {title}", "", head, sep]
    for arm, rec in rows:
        cells = []
        for _, key in cols:
            if rec is None or key not in rec or rec[key] is None:
                cells.append("—")
                continue
            cells.append(pct(rec[key]))
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def absolutes(doc):
    if not doc:
        return ""
    b = doc["models"]["base"]
    extra = " / ".join(f"{k} {b[k]:.4f}" for k in ("rkl", "fkl", "jsd") if k in b)
    return f"base 绝对：{extra}（{b.get('n_positions', '?'):,} pos）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="outputs/mass_select_20261205/eval")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ev = Path(args.eval_dir)
    old = load(ev / "holdout_repl64.json")
    # sumrf's old (contaminated) numbers live in the mixed_loss_3arm eval dir
    mixed_ev = ev.parents[1] / "mixed_loss_3arm_20261202" / "eval"
    old_mixed = load(mixed_ev / "holdout_repl64.json")
    if old and old_mixed:
        for name, rec in old_mixed["models"].items():
            old["models"].setdefault(name, rec)
    rest = load(ev / "holdout_restdisjoint.json")
    bench = load(ev / "bench_student_kl.json")
    snaps = load(ev / "holdout_restdisjoint_sumrf_snaps.json")
    teach = load(ev / "teacher_eval_kl.json")
    teach_mixed = load(mixed_ev / "teacher_eval_kl.json")
    if teach and teach_mixed:
        for name, rec in teach_mixed["models"].items():
            teach["models"].setdefault(name, rec)

    s_old = series(old, True, old_keys=True)
    s_rest = series(rest, True)
    s_bench = series(bench, False)
    s_snaps = series(snaps, True)
    s_teach = series(teach, False, old_keys=True)

    names = ["base"] + ARMS
    md = ["# Prompt-disjoint held-out 重评（mass_select 三臂 + sumrf，step 0200）", ""]
    md.append("旧 held-out 集（repl64）与固定池训练共用 16 个 query（query 级污染）；"
              "两个新集合的题目均未参与训练。正 = 比 base 更接近 teacher。")
    md.append("")
    md.append(f"- repl64（旧，同 16 训练 query）: {hdr(old)}")
    md.append(f"- restdisjoint16（新，train_rest 未见题 × base rollouts）: {hdr(rest)}")
    md.append(f"- bench-student（新，aime24/25+amc23 全 100 题 × base rollouts）: {hdr(bench)}")
    md.append(f"- teacher-eval（旧参照，teacher 轨迹）: {hdr(teach)}")
    md.append("")
    md.append(absolutes(old) + " ｜ " + absolutes(rest) + " ｜ " + absolutes(bench))
    md.append("")
    md.append(table([(ARM_LABELS.get(n, n), s_old.get(n)) for n in ["base"] + OLD_ARMS],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction"),
                     ("JSD red.", "jsd_reduction")],
                    "repl64（旧，query 有污染）"))
    md.append(table([(ARM_LABELS.get(n, n), s_rest.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction"),
                     ("JSD red.", "jsd_reduction")],
                    "restdisjoint16（新，in-distribution 未见题）"))
    md.append(table([(ARM_LABELS.get(n, n), s_bench.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction")],
                    "bench-student（新，off-distribution 未见题）"))
    md.append(table([(n, s_teach.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction")],
                    "teacher-eval（旧参照，teacher 轨迹，仅 mass 臂）"))
    if snaps:
        md.append(table([(n, s_snaps.get(n)) for n in s_snaps],
                        [("RKL red.", "rkl_reduction"),
                         ("FKL red.", "fkl_reduction"),
                         ("JSD red.", "jsd_reduction")],
                        "sumrf 复训快照（restdisjoint16）"))
    md.append("> sumrf = traj_run_sumrf_20261204 复训（与 mixed_loss_3arm sum_rkl_fkl 同配置"
              "同种子），旧口径对照取 mixed_loss_3arm/eval 的 sum_rkl_fkl 数字。")
    md.append("")

    out = Path(args.out) if args.out else ev / "holdout_disjoint_summary.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"saved {out}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
