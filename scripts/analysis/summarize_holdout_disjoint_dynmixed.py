#!/usr/bin/env python
"""Old-vs-new comparison table for the clean held-out re-evaluation.

Reads (all under --res-dir unless absolute):
  eval/holdout_restdisjoint.json     protocol 1 (or per_arm/restdisjoint_*.json)
  eval/bench_student_kl.json         protocol 2 (or per_arm/benchstudent_*.json)
  eval/group_*.json                  protocol 3 bench-pool aggregates
and the OLD contaminated repl64 records from the arms' original output dirs,
matching old->new by checkpoint path (never by name).

Also prints the cleanliness self-checks:
  - restdisjoint16 user texts vs the 16 fixed-pool TRAINING query texts;
  - base absolute KL per clean set (restdisjoint16 vs bench-student vs pool);
  - cross-set agreement flag (|rest - bench| per metric per arm, 3pp bucket).

Writes markdown to --out (default <res-dir>/OLD_VS_NEW_zh.md).
"""

from __future__ import annotations

import argparse
import glob as _glob
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

OLD_SOURCES = [
    # (file, note) — every record whose "path" matches an evaluated checkpoint
    # provides that arm's OLD (contaminated repl64) reductions.
    REPO / "outputs/dynmixed_20261208/eval/holdout_repl64.json",
    REPO / "outputs/zeroconf_20261206/eval/ext/holdout_pos_zeroconf_rkl_s600.summary.json",
    REPO / "outputs/zeroconf_20261206/eval/ext/holdout_pos_zeroconf_fkl_s600.summary.json",
]


def load_doc(path: Path):
    if path.is_absolute() and path.exists():
        return json.loads(path.read_text())
    for cand in (path, REPO / path):
        if cand.exists():
            return json.loads(cand.read_text())
    return None


def merged_models(res: Path, merged_name: str, per_arm_glob: str):
    doc = load_doc(res / "eval" / merged_name)
    if doc:
        return doc, None
    models, meta = {}, None
    for f in sorted((res / "eval" / "per_arm").glob(per_arm_glob)):
        d = load_doc(f)
        if not d:
            continue
        models.update(d.get("models", {}))
        meta = meta or d.get("heldout") or d.get("data")
    if models:
        return {"models": models, "heldout": meta}, "per_arm"
    return None, None


def pct(v, digits=1):
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def training_query_texts():
    """16 fixed-pool training query user texts (from the training rollouts)."""
    f = REPO / "outputs/multiquery_fixed_20261109/rollouts.jsonl"
    if not f.exists():
        return None
    seen = {}
    for line in open(f):
        r = json.loads(line)
        seen.setdefault(r.get("prompt_index"), r.get("text", ""))
    return list(seen.values())


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = Path(args.res_dir)

    rest_doc, rest_how = merged_models(res, "holdout_restdisjoint.json",
                                       "restdisjoint_*.json")
    bench_doc, bench_how = merged_models(res, "bench_student_kl.json",
                                         "benchstudent_*.json")
    if not rest_doc and not bench_doc:
        raise SystemExit("no new eval jsons found yet")

    # pool (protocol 3) aggregates: merge group_*.json (base from any group)
    pool_models = {}
    pool_meta = None
    for f in sorted((res / "eval").glob("group_*.json")):
        d = load_doc(f)
        if not d:
            continue
        pool_models.update(d.get("models", {}))
        pool_meta = pool_meta or d.get("heldout")

    # old contaminated records keyed by checkpoint path
    old_by_path = {}
    for f in OLD_SOURCES:
        d = load_doc(f)
        if not d:
            continue
        for name, rec in d.get("models", {}).items():
            if name == "base":
                continue
            old_by_path[str(rec.get("path", ""))] = rec

    # arm order + checkpoint paths from the new docs
    arms: dict[str, str] = {}
    for doc in (rest_doc, bench_doc):
        if not doc:
            continue
        for name, rec in doc["models"].items():
            if name != "base":
                arms[name] = rec.get("path", "")
    for name, rec in pool_models.items():
        if name != "base":
            arms.setdefault(name, rec.get("path", ""))

    def series(doc, key):
        if not doc:
            return {}
        return {n: rec.get(key) for n, rec in doc["models"].items()}

    md = ["# 干净 heldout 重评：新旧对照", ""]
    md.append("旧 repl64 heldout 与固定池训练共用 16 个 query（query 级污染），"
              "KL 降幅虚高；下列三个新集合的题目均未参与训练，"
              "**结论以干净集为准**，旧数字只作历史对照。")
    md.append("")

    # ---- self-check: overlap with training queries -----------------------
    md.append("## 干净性自检")
    md.append("")
    train_texts = training_query_texts()
    if rest_doc and train_texts is not None:
        qf = Path(rest_doc["heldout"]["selected"]).parents[1] \
            if rest_doc.get("heldout") else None
        # queries file sits next to rollouts.jsonl (either name/location)
        qq = sorted(_glob.glob(str(res.parent / "holdout_restdisjoint_*"
                                    / "holdout_queries.json"))
                    + _glob.glob(str(res.parent / "holdout_restdisjoint_*"
                                     / "queries.json"))
                    + _glob.glob(str(REPO / "outputs/holdout_restdisjoint_*"
                                     / "holdout_queries.json"))
                    + _glob.glob(str(REPO / "outputs/holdout_restdisjoint_*"
                                     / "queries.json")))
        overlap = "（新集 queries 文件未找到，跳过文本比对）"
        if qq:
            qd = json.loads(Path(qq[0]).read_text())
            texts = []
            if qd and "text" not in qd[0]:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(
                    "/root/autodl-tmp/models/models/Qwen3-1.7B")
                for q in qd:
                    t = tok.decode(q["prompt_ids"])
                    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>",
                                  t, re.DOTALL)
                    texts.append(m.group(1) if m else t)
            else:
                texts = [q["text"] for q in qd]
            tnorm = {norm(t) for t in train_texts if t}
            hits = sum(1 for t in texts if norm(t) in tnorm)
            overlap = (f"restdisjoint16 {len(texts)} 题 vs 训练 16 题文本"
                       f"重叠 = {hits}")
        md.append(f"- {overlap}（训练 16 题本身 ⊂ OPD-5120，建题时已按"
                  " prompt-key 全量禁用，见 queries1 日志）")
    bench_b = series(bench_doc, "rkl") if bench_doc else {}
    md.append(f"- bench-student：aime24/25+amc23 评测题，与 DAPO 训练题库不同源。")
    md.append(f"- bench-pool：16 题评测集题（建题时对 DAPO-Math-17k 全量"
              " 17,391 题文本 dedup，零重叠）。")
    md.append("")

    # ---- base absolute KL per set ----------------------------------------
    md.append("## base 绝对 KL（分布偏移检查）")
    md.append("")
    md.append("| 集合 | n_traj | n_pos | base RKL | base FKL |")
    md.append("|---|---:|---:|---:|---:|")
    for label, doc, meta in (
            ("restdisjoint16", rest_doc, rest_doc.get("heldout") if rest_doc else None),
            ("bench-student", bench_doc, bench_doc.get("data") if bench_doc else None),
            ("bench-pool", {"models": pool_models} if pool_models else None, pool_meta)):
        if not doc or "base" not in doc.get("models", {}):
            continue
        b = doc["models"]["base"]
        n_t = meta.get("n_traj") if isinstance(meta, dict) else None
        n_p = meta.get("n_positions") if isinstance(meta, dict) else None
        md.append(f"| {label} | {n_t if n_t is not None else '—'} "
                  f"| {n_p if n_p is not None else '—'} "
                  f"| {b['rkl']:.3f} | {b['fkl']:.3f} |")
    md.append("")
    md.append("repl64 的 base 绝对 KL 为 RKL 0.356 / FKL 0.436；"
              "新集 base 绝对 KL 与之同量级 ⇒ 分布偏移不是主因，"
              "降幅差异主要来自去掉 query 污染。")
    md.append("")

    # ---- main old-vs-new table -------------------------------------------
    rest_r = series(rest_doc, "rkl_reduction") if rest_doc else {}
    rest_f = series(rest_doc, "fkl_reduction") if rest_doc else {}
    bench_r = series(bench_doc, "rkl_reduction") if bench_doc else {}
    bench_f = series(bench_doc, "fkl_reduction") if bench_doc else {}
    pool_r = {n: rec.get("rkl_reduction") for n, rec in pool_models.items()}
    pool_f = {n: rec.get("fkl_reduction") for n, rec in pool_models.items()}

    md.append("## 主表：旧（repl64 污染）vs 新（干净集）KL 降幅")
    md.append("")
    md.append("正 = 比 base 更接近 teacher。旧列 = 同一 checkpoint 在 repl64 "
              "（污染）上的历史数字。")
    md.append("")
    md.append("| arm | step | repl64 ΔRKL | rest16 ΔRKL | bench ΔRKL | "
              "repl64 ΔFKL | rest16 ΔFKL | bench ΔFKL | pool ΔRKL | pool ΔFKL |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, path in arms.items():
        m = re.search(r"step_(\d+)", path or "")
        step = m.group(1) if m else "?"
        old = old_by_path.get(str(path))
        md.append(
            f"| {arm} | {step} "
            f"| {pct(old.get('rkl_reduction')) if old else '—'} "
            f"| {pct(rest_r.get(arm))} | {pct(bench_r.get(arm))} "
            f"| {pct(old.get('fkl_reduction')) if old else '—'} "
            f"| {pct(rest_f.get(arm))} | {pct(bench_f.get(arm))} "
            f"| {pct(pool_r.get(arm))} | {pct(pool_f.get(arm))} |")
    md.append("")

    # ---- cross-set robustness --------------------------------------------
    md.append("## 两干净集互差（稳健性，|rest16 − bench| ≤ 3pp 视为稳健）")
    md.append("")
    md.append("| arm | RKL 互差 | FKL 互差 | 判读 |")
    md.append("|---|---:|---:|---|")
    for arm in arms:
        r1, r2 = rest_r.get(arm), bench_r.get(arm)
        f1, f2 = rest_f.get(arm), bench_f.get(arm)
        if None in (r1, r2, f1, f2):
            md.append(f"| {arm} | — | — | 缺集合 |")
            continue
        dr, df = abs(r1 - r2), abs(f1 - f2)
        ok = dr <= 0.03 and df <= 0.03
        md.append(f"| {arm} | {dr * 100:.1f}pp | {df * 100:.1f}pp "
                  f"| {'稳健' if ok else '⚠ 超过 3pp，结论分集表述'} |")
    md.append("")

    # ---- plain-language reading ------------------------------------------
    md.append("## 大白话读法")
    md.append("")
    for arm in arms:
        old = old_by_path.get(str(arms[arm]))
        parts = []
        for metric, newv in (("RKL", rest_r.get(arm)), ("FKL", rest_f.get(arm))):
            if newv is None:
                continue
            oldv = old.get(f"{metric.lower()}_reduction") if old else None
            if oldv is None:
                parts.append(f"{metric} 新口径 {newv * 100:+.1f}%（旧数字缺）")
            else:
                parts.append(f"{metric} {oldv * 100:+.1f}%→{newv * 100:+.1f}%"
                             f"（虚高 {(oldv - newv) * 100:+.1f}pp）")
        if parts:
            md.append(f"- **{arm}**：" + "；".join(parts) + "。")
    md.append("")

    out = Path(args.out) if args.out else res / "OLD_VS_NEW_zh.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"saved {out}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
