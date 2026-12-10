#!/usr/bin/env python
"""Summarize the prompt-disjoint held-out re-evaluation for mixed_loss_3arm.

Same layout as ``summarize_holdout_disjoint_fkldom.py`` but for the six
mixed_loss_3arm_20261202 arms that still have step_0200 weights on this
mirror (benefit / half / lh_rand_s2 / lh_rand_s3 were deleted to free disk),
and with a separate ``--old-eval-dir`` because the old (contaminated repl64)
eval lives in ``outputs/mixed_loss_3arm_20261202/eval`` while the new clean
evals are written to ``eval_heldout_redo_20261210``.

Reads from ``--old-eval-dir``:
  holdout_repl64.json        old held-out (same 16 training queries; biased)
  teacher_eval_kl.json       existing teacher-trajectory eval (context only)
Reads from ``--eval-dir``:
  holdout_restdisjoint.json  NEW: 16 unseen train_rest queries, base rollouts
  bench_student_kl.json      NEW: base rollouts on aime24/25 + amc23 questions

Writes ``holdout_disjoint_summary.md`` with per-track RKL/FKL(/JSD)
reductions vs the base student, old vs new side by side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ["double_fkl", "sum_rkl_fkl", "lh_rand_s1", "reverse",
        "lh_rule", "lh_rule_rev"]


def load(path):
    p = Path(path)
    return json.load(open(p)) if p.exists() else None


def pct(v):
    return "—" if v is None else f"{v * 100:+.1f}%"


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
            if key.endswith("n_traj") or key.endswith("n_pos"):
                cells.append(f"{rec[key]:,}")
            else:
                cells.append(pct(rec[key]))
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir",
                    default="outputs/mixed_loss_3arm_20261202/"
                            "eval_heldout_redo_20261210")
    ap.add_argument("--old-eval-dir",
                    default="outputs/mixed_loss_3arm_20261202/eval")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ev = Path(args.eval_dir)
    old_ev = Path(args.old_eval_dir)
    old = load(old_ev / "holdout_repl64.json")
    rest = load(ev / "holdout_restdisjoint.json")
    bench = load(ev / "bench_student_kl.json")
    teach = load(old_ev / "teacher_eval_kl.json")

    def series(doc, use_jsd):
        out = {}
        if not doc:
            return out
        for name, rec in doc["models"].items():
            entry = {"rkl_reduction": rec.get("rkl_reduction"),
                     "fkl_reduction": rec.get("fkl_reduction")}
            if use_jsd:
                entry["jsd_reduction"] = rec.get("jsd_reduction")
            out[name] = entry
        return out

    s_old = series(old, True)
    s_rest = series(rest, True)
    s_bench = series(bench, False)
    s_teach = series(teach, False)

    def hdr(meta):
        if not meta:
            return "（缺文件）"
        h = meta.get("heldout") or meta.get("data", {}).get("glob", "")
        n_t = meta.get("heldout", {}).get("n_traj") if isinstance(
            meta.get("heldout"), dict) else meta.get("data", {}).get("n_rows")
        n_p = (meta.get("heldout") or {}).get("n_positions") \
            if isinstance(meta.get("heldout"), dict) \
            else meta.get("data", {}).get("n_positions")
        return f"{h} · {n_t} traj · {n_p:,} pos" if n_t else str(h)

    names = ["base"] + ARMS
    md = ["# Prompt-disjoint held-out re-evaluation (mixed_loss_3arm, step 0200)", ""]
    md.append("旧 held-out 集（selected_repl64）与固定池训练共用 16 个 query，"
              "query 级有污染；以下两个新集合的题目均未出现在训练中。"
              "本轮重评六臂（benefit / half / lh_rand_s2 / lh_rand_s3 权重已删，"
              "不在本轮范围内）。")
    md.append("")
    md.append(f"- repl64（旧，同 16 个训练 query）: {hdr(old)}")
    md.append(f"- restdisjoint16（新，train_rest 未见过的问题）: {hdr(rest)}")
    md.append(f"- bench-student（新，aime24/25+amc23 题, base 学生轨迹）: {hdr(bench)}")
    md.append(f"- teacher-eval（参照,同题 teacher 轨迹）: {hdr(teach)}")
    md.append("")
    md.append(table([(n, s_old.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction"),
                     ("JSD red.", "jsd_reduction")],
                    "repl64（旧，query 有污染）"))
    md.append(table([(n, s_rest.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction"),
                     ("JSD red.", "jsd_reduction")],
                    "restdisjoint16（新，未见问题, in-distribution）"))
    md.append(table([(n, s_bench.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction")],
                    "bench-student（新，aime24/25+amc23, 未见问题）"))
    md.append(table([(n, s_teach.get(n)) for n in names],
                    [("RKL red.", "rkl_reduction"),
                     ("FKL red.", "fkl_reduction")],
                    "teacher-eval（参照，teacher 轨迹）"))

    out = Path(args.out) if args.out else ev / "holdout_disjoint_summary.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"saved {out}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
