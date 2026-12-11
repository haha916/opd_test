#!/usr/bin/env python
"""New-vs-old heldout comparison table for the zeroconf_20261206 ext arms.

Arms evaluated on this mirror (others' clean re-evals already live on
opd_test, so they are skipped here):
  zc_rkl_s600 = zeroconf_20261206/zeroconf_rkl/train_ext/run1/step_0600
  zc_fkl_s600 = zeroconf_20261206/zeroconf_fkl/train_ext/run1/step_0600
  sumrf       = traj_run_sumrf_20261204/train/step_0200 (anchor: must
                reproduce the mass/sumrf redo within small noise)

Old (query-contaminated repl64) comparators:
  * SAME-WEIGHT s600 rows: outputs/zeroconf_20261206/eval/ext/
    holdout_pos_zeroconf_{rkl,fkl}_s600.summary.json
  * step_0200 rows (weights deleted, historical only):
    outputs/zeroconf_20261206/eval/holdout_repl64.json
  * sumrf original (mixed_loss_3arm sum_rkl_fkl, different weights):
    outputs/mixed_loss_3arm_20261202/eval/holdout_repl64.json

Reads from --eval-dir:
  holdout_restdisjoint.json              NEW clean (16 unseen train_rest q)
  bench_student_kl.json                  NEW clean (aime24/25+amc23, 400 traj)
Writes holdout_disjoint_summary.md next to them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ["zc_rkl_s600", "zc_fkl_s600", "sumrf"]
ARM_LABELS = {
    "zc_rkl_s600": "zc_rkl_s600（zero-conf 选位 + RKL，ext step_0600）",
    "zc_fkl_s600": "zc_fkl_s600（zero-conf 选位 + FKL，ext step_0600）",
    "sumrf": "sumrf（sum_rkl_fkl 复训 step_0200，锚点臂）",
}
OLD_S600_FILE = {
    "zc_rkl_s600": "holdout_pos_zeroconf_rkl_s600.summary.json",
    "zc_fkl_s600": "holdout_pos_zeroconf_fkl_s600.summary.json",
}
OLD_S600_KEY = {"zc_rkl_s600": "zeroconf_rkl", "zc_fkl_s600": "zeroconf_fkl"}


def load(path):
    p = Path(path)
    return json.load(open(p)) if p.exists() else None


def pct(v):
    return "—" if v is None else f"{v * 100:+.1f}%"


def get(doc, name, key):
    if not doc:
        return None
    return doc.get("models", {}).get(name, {}).get(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--zeroconf-eval",
                    default="outputs/zeroconf_20261206/eval")
    ap.add_argument("--mixed-eval",
                    default="outputs/mixed_loss_3arm_20261202/eval")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ev = Path(args.eval_dir)
    rest = load(ev / "holdout_restdisjoint.json")
    bench = load(ev / "bench_student_kl.json")
    pool = load(ev / "benchpool_group.json")
    zc = Path(args.zeroconf_eval)
    old_s600 = {a: load(zc / "ext" / f) for a, f in OLD_S600_FILE.items()}
    old_s200 = load(zc / "holdout_repl64.json")
    old_sumrf = load(args.mixed_eval + "/holdout_repl64.json")

    md = ["# 换题 heldout 重评：zeroconf ext 两臂 + sumrf 锚点（新 vs 旧）", ""]
    md.append("正 = 比 base 更接近 teacher。旧 = repl64（与训练共用 16 query，"
              "污染口径）；s600 旧行与本次被评权重相同，s200 行权重已删、仅作"
              "历史对照。")
    md.append("")
    md.append("| arm | ΔRKL rest | ΔFKL rest | ΔJSD rest | ΔRKL bench | "
              "ΔFKL bench | ΔRKL pool | ΔFKL pool | 旧s600 ΔRKL/ΔFKL | "
              "旧s200 ΔRKL/ΔFKL |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        r_r = get(rest, arm, "rkl_reduction")
        r_f = get(rest, arm, "fkl_reduction")
        r_j = get(rest, arm, "jsd_reduction")
        b_r = get(bench, arm, "rkl_reduction")
        b_f = get(bench, arm, "fkl_reduction")
        p_r = get(pool, arm, "rkl_reduction")
        p_f = get(pool, arm, "fkl_reduction")
        if arm == "sumrf":
            o600 = "—（无同权重旧行）"
            o200 = "—"
            if old_sumrf:
                rec = old_sumrf["models"].get("sum_rkl_fkl")
                if rec:
                    o200 = (f"{rec['rkl_reduction'] * 100:+.1f} / "
                            f"{rec['fkl_reduction'] * 100:+.1f}（原件）")
        else:
            o6 = old_s600.get(arm, {}).get("models", {}).get(
                OLD_S600_KEY[arm], {})
            o600 = (f"{o6.get('rkl_reduction', 0) * 100:+.1f} / "
                    f"{o6.get('fkl_reduction', 0) * 100:+.1f}" if o6 else "—")
            o2 = old_s200.get("models", {}).get(
                "zeroconf_rkl" if arm == "zc_rkl_s600" else "zeroconf_fkl",
                {}) if old_s200 else {}
            o200 = (f"{o2.get('rkl_reduction', 0) * 100:+.1f} / "
                    f"{o2.get('fkl_reduction', 0) * 100:+.1f}" if o2 else "—")
        md.append(f"| {arm} | {pct(r_r)} | {pct(r_f)} | {pct(r_j)} | "
                  f"{pct(b_r)} | {pct(b_f)} | {pct(p_r)} | {pct(p_f)} | "
                  f"{o600} | {o200} |")
    md.append("")
    md.append("pool = bench-pool（评测集 16 题 × 64 选 4），题目分布 ≠ DAPO 学生"
              "轨迹，量级偏低属分布效应；稳健性判据只用在 rest ↔ bench 两套"
              "学生轨迹集上。")
    md.append("")

    # base absolutes + robustness check
    for label, doc in (("restdisjoint16", rest), ("bench-student", bench),
                       ("bench-pool", pool)):
        b = doc.get("models", {}).get("base") if doc else None
        if b:
            vals = " / ".join(f"{k} {b[k]:.4f}" for k in ("rkl", "fkl", "jsd")
                              if k in b)
            md.append(f"base 绝对（{label}）：{vals}（{b.get('n_positions', '?'):,} pos）")
    repl = old_s200.get("models", {}).get("base") if old_s200 else None
    if repl:
        md.append(f"base 绝对（旧 repl64）：rkl {repl['rkl']:.4f} / "
                  f"fkl {repl['fkl']:.4f} / jsd {repl['jsd']:.4f}"
                  f"（{old_s200['heldout'].get('n_positions', '?'):,} pos）")
    md.append("")

    md.append("**两套干净集互差**（|rest − bench|，判据 ≤3pp 视为稳健）：")
    for arm in ARMS:
        for k in ("rkl_reduction", "fkl_reduction"):
            a, b = get(rest, arm, k), get(bench, arm, k)
            if a is not None and b is not None:
                d = abs(a - b) * 100
                flag = "OK" if d <= 3.0 else "**>3pp**"
                md.append(f"- {arm} {k.split('_')[0].upper()}: "
                          f"{d:.1f}pp {flag}")
    md.append("")

    # magnitude ratio clean/old (same-weight s600 rows)
    md.append("**干净/污染量级比**（同权重 s600 旧行）：")
    for arm in ("zc_rkl_s600", "zc_fkl_s600"):
        o6 = old_s600.get(arm, {}).get("models", {}).get(OLD_S600_KEY[arm], {})
        for k_new, doc_new, k_old in (
                ("rkl_reduction", rest, "rkl_reduction"),
                ("fkl_reduction", rest, "fkl_reduction")):
            n, o = get(rest, arm, k_new), o6.get(k_old)
            if n is not None and o:
                md.append(f"- {arm} {k_new.split('_')[0].upper()}: "
                          f"{n / o:.2f}×（{pct(o)} → {pct(n)}）")
    md.append("")

    # bench per-bench numbers
    if bench:
        md.append("**逐 bench**（bench-student，ΔRKL / ΔFKL）：")
        md.append("")
        md.append("| arm | " + " | ".join(
            f"{b} ΔRKL/ΔFKL" for b in ("aime24", "aime25", "amc23")) + " |")
        md.append("|---|" + "---:|" * 3 + "|")
        for arm in ARMS:
            bb = bench.get("models", {}).get(arm, {}).get("by_bench")
            if not bb:
                continue
            cells = [
                f"{bb[b].get('rkl_reduction', 0) * 100:+.1f} / "
                f"{bb[b].get('fkl_reduction', 0) * 100:+.1f}"
                for b in ("aime24", "aime25", "amc23")]
            md.append(f"| {arm} | " + " | ".join(cells) + " |")
        md.append("")

    text = "\n".join(md)
    print(text)
    out = args.out or str(ev / "holdout_disjoint_summary.md")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(text, encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
