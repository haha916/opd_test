#!/usr/bin/env python
"""New-vs-old held-out comparison for the 7 entropy-gated arms (20261127).

Old numbers come from the CONTAMINATED repl64 held-out (same 16 queries as
training); they stay untouched in their original per-experiment eval dirs and
are only referenced here for the side-by-side table.

New numbers come from the clean, prompt-disjoint sets written by
run_heldout_entropy7_20261211.sh into outputs/heldout_entropy7_20261211/eval:

  restdisjoint_g*.json   protocol 1 (16 unseen train_rest queries)
  benchstudent_g*.json   protocol 2 (aime24/25+amc23, base-student rollouts)
  benchpool_g*.json      protocol 3 (16 stratified eval-benchmark problems)

Writes holdout_disjoint_summary.md next to them (new file; never overwrites
any pre-existing eval product).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "outputs/heldout_entropy7_20261211/eval"
OUT = EV / "holdout_disjoint_summary.md"

ARMS = [
    "bb_rkl", "he_rkl", "he_fkl", "shl_rkl", "slh_rkl", "ble_rkl", "ble_fkl",
]

# arm -> (old repl64 eval json, key of the arm inside that json)
OLD = {
    "bb_rkl": ("outputs/highbb_full_vs_partial_20261127/eval/holdout_repl64.json", "full"),
    "he_rkl": ("outputs/highent1_full_vs_full_20261127/eval/holdout_repl64.json", "full10"),
    "he_fkl": ("outputs/fkl_arms_20261127/eval/holdout_repl64.json", "fkl_full10"),
    "shl_rkl": ("outputs/stu_high_tea_low_vs_base_20261127/eval/holdout_repl64.json", "new"),
    "slh_rkl": ("outputs/stu_low_tea_high_vs_base_20261127/eval/holdout_repl64.json", "new"),
    "ble_rkl": ("outputs/both_low_ent_vs_base_20261127/eval/holdout_repl64.json", "rkl"),
    "ble_fkl": ("outputs/both_low_ent_vs_base_20261127/eval/holdout_repl64.json", "fkl"),
}

ARM_DESC = {
    "bb_rkl": "broad-broad RKL (高bb3600, H_S/H_T 均>0.5 宽域)",
    "he_rkl": "高熵 RKL (H_S>1.0)",
    "he_fkl": "高熵 FKL (H_S>1.0)",
    "shl_rkl": "H_S>1 & H_T<1 RKL (HL 象限)",
    "slh_rkl": "H_S<1 & H_T>1 RKL (LH 象限)",
    "ble_rkl": "双低熵 RKL (H_S<1 & H_T<1, LL 象限)",
    "ble_fkl": "双低熵 FKL (H_S<1 & H_T<1, LL 象限)",
}


def load_merged(pattern):
    docs = sorted(EV.glob(pattern))
    merged = {}
    meta = None
    full = None
    for f in docs:
        d = json.loads(f.read_text())
        merged.update(d.get("models", {}))
        m = d.get("heldout") or {}
        if not isinstance(m, dict) or not m:
            m = d.get("data", {})
        meta = m
        if full is None:
            full = d
    if "base" not in merged:
        return None, meta
    doc = dict(full)
    doc["models"] = merged
    doc["merged_from"] = [f.name for f in docs]
    return doc, meta


def load_old(arm):
    rel, key = OLD[arm]
    p = REPO / rel
    if not p.exists():
        return None
    rec = json.loads(p.read_text())["models"].get(key)
    if rec is None:
        return None
    return {"rkl_red": rec["rkl_reduction"], "fkl_red": rec["fkl_reduction"],
            "rkl_abs": rec["rkl"], "fkl_abs": rec["fkl"], "src": rel}


def pct(v, digits=1):
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def absf(v):
    return "—" if v is None else f"{v:.4f}"


def main():
    new_rest, meta_rest = load_merged("restdisjoint_g*.json")
    new_bench, meta_bench = load_merged("benchstudent_g*.json")
    new_pool, meta_pool = load_merged("benchpool_g*.json")

    # merged single-file eval jsons (zeroconf-style layout, for the git upload)
    for name, doc in [("holdout_restdisjoint.json", new_rest),
                      ("bench_student_kl.json", new_bench),
                      ("benchpool_group.json", new_pool)]:
        if doc:
            (EV / name).write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    base_abs = {}
    for label, doc in [("repl64(旧)", None), ("restdisjoint16", new_rest),
                       ("bench-student", new_bench), ("bench-pool", new_pool)]:
        if label == "repl64(旧)":
            src = REPO / OLD["ble_rkl"][0]
            if src.exists():
                b = json.loads(src.read_text())["models"]["base"]
                base_abs[label] = (b["rkl"], b["fkl"])
            continue
        if doc:
            base_abs[label] = (doc["models"]["base"]["rkl"],
                               doc["models"]["base"]["fkl"])

    lines = [
        "# 换题 heldout 重评（修正 query 污染）— 20261127 熵门控七臂 step_0200", "",
        "旧 repl64 held-out 与固定池训练共用同一批 16 个 query（query 级重叠 16/16，",
        "只是重采轨迹），实测使 KL 降幅虚高。以下全部新集合的题目均未参与训练，",
        "新结论一律以干净集为准；旧数字仅作历史对照（原文件未改动）。", "",
        "## base 绝对 KL（分布偏移检查）", "",
        "| 集合 | base RKL | base FKL |", "|---|---:|---:|",
    ]
    for label, (r, f) in base_abs.items():
        lines.append(f"| {label} | {absf(r)} | {absf(f)} |")
    lines += [
        "", "restdisjoint16 与 repl64 的 base 绝对 KL 接近 ⇒ 分布偏移不是主因，",
        "旧口径的虚高才是。bench 系题目分布 ≠ DAPO，量级差异含分布效应。", "",
        "## 新旧对照（正 = 比 base 更接近 teacher；降幅 %）", "",
        "新口径下 `restdisjoint16`（in-distribution 口径，train_rest 抽题）与",
        "`bench-pool`/`bench-student`（off-distribution 口径，评测集题目）。",
        "两个干净集合互差 ≤3pp 记为稳健。", "",
    ]

    def arm_row(arm):
        old = load_old(arm)
        cells = [f"**{arm}**", ARM_DESC[arm]]
        # old
        cells += [pct(old["rkl_red"]) if old else "—",
                  pct(old["fkl_red"]) if old else "—"]
        # new per set
        vals = {}
        for name, doc in [("rest", new_rest), ("bench", new_bench),
                          ("pool", new_pool)]:
            rec = (doc or {}).get("models", {}).get(arm)
            vals[name] = (rec.get("rkl_reduction"), rec.get("fkl_reduction")) \
                if rec else (None, None)
        cells += [pct(vals["rest"][0]), pct(vals["rest"][1]),
                  pct(vals["pool"][0]), pct(vals["pool"][1]),
                  pct(vals["bench"][0]), pct(vals["bench"][1])]
        # robustness between the two protocol-1/2 clean sets (restdisjoint16
        # vs bench-student); bench-pool serves the quadrant analysis
        r1, f1 = vals["rest"]
        r2, f2 = vals["bench"]
        if None not in (r1, r2, f1, f2):
            ok_r = abs(r1 - r2) <= 0.03
            ok_f = abs(f1 - f2) <= 0.03
            cells.append("RKL✓ FKL✓" if (ok_r and ok_f)
                         else ("RKL✓" if ok_r else
                               ("FKL✓" if ok_f else "—")))
        else:
            cells.append("—")
        return "| " + " | ".join(cells) + " |"

    lines += [
        "| arm | 说明 | RKL(旧repl64) | FKL(旧repl64) "
        "| RKL(rest16) | FKL(rest16) | RKL(bench-pool) | FKL(bench-pool) "
        "| RKL(bench-stu) | FKL(bench-stu) | 稳健(互差≤3pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines += [arm_row(a) for a in ARMS]

    for label, meta in [("restdisjoint16", meta_rest),
                        ("bench-student", meta_bench),
                        ("bench-pool", meta_pool)]:
        if meta:
            n_t = meta.get("n_traj")
            n_p = meta.get("n_positions") or meta.get("n_rows")
            lines.append(f"\n- {label}: {n_t} traj / {n_p:,} pos"
                         if n_t else f"\n- {label}: {meta}")

    lines += [
        "", "## 口径提醒",
        "",
        "- bench 系（bench-pool / bench-student）题目分布与 DAPO 训练分布不同，",
        "  两者降幅差异含分布效应，不能全部归因「同题记忆」。",
        "- 象限/熵分层见同目录 `QUADRANTS_zh.md`（LL 占 ~86% 质量，勿用 per-position 比值）。",
        "- 旧 repl64 评测产物保留在各自实验目录下，未删除/未覆盖。",
    ]

    # per-benchmark breakdown for bench-student (aime24 / aime25 / amc23)
    if new_bench:
        blines = ["# bench-student 分 benchmark（正 = 改善）", "",
                  "| arm | RKL aime24 | FKL aime24 | RKL aime25 | FKL aime25 "
                  "| RKL amc23 | FKL amc23 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in ["base"] + ARMS:
            rec = new_bench["models"].get(arm)
            if not rec:
                continue
            cells = [arm]
            for b in ("aime24", "aime25", "amc23"):
                bb = rec.get("by_bench", {}).get(b)
                if bb:
                    cells.append(pct(bb.get("rkl_reduction")))
                    cells.append(pct(bb.get("fkl_reduction")))
                else:
                    cells += ["—", "—"]
            blines.append("| " + " | ".join(cells) + " |")
        (EV / "bench_student_bybench.md").write_text(
            "\n".join(blines) + "\n", encoding="utf-8")

    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
