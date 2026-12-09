#!/usr/bin/env python
"""Detect degenerate tail repetition (token loops) in benchmark eval outputs.

For every sample in ``<eval-dir>/<benchmark>.jsonl`` tokenize the generated
text with the *base* tokenizer and compute:

  tail_distinct_ratio    distinct / total tokens in the last --tail tokens
  max_same_run           longest run of one identical token in the tail
  periodic_len / period  longest suffix whose tokens are periodic with period
                         p <= --max-period; repeats = periodic_len / p
  repeated_16gram_frac   fraction of tail 16-grams appearing >= 2 times
  tail_line_repeat       fraction of non-empty tail lines that are duplicates

A sample is flagged as a tail loop when
  periodic_len >= --min-periodic-len and repeats >= 3
  or max_same_run >= --min-same-run
  or repeated_16gram_frac >= --min-16gram-frac.

Usage:
  python -I scripts/analysis/analyze_eval_tail_loops.py \
    --runs rkl=outputs/allpos_rkl_T1p1_20261119/eval \
           fkl=outputs/fkl_allpos_20261118/eval \
    --out outputs/tail_loops_20261125/summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOK = "/root/autodl-tmp/models/models/Qwen3-1.7B"


def periodic_suffix(ids, max_period):
    """Longest tail suffix made of >= 2 consecutive copies of a block.

    k counts matching pairs walking backwards; L = k + p is the suffix
    length.  Requiring k >= p means at least two full copies, so a suffix
    with no repetition never qualifies (the old code returned p for k=0).
    """
    n = len(ids)
    best_len, best_p = 0, 0
    for p in range(1, min(max_period, n // 2) + 1):
        k = 0
        while k < n - p and ids[-1 - k] == ids[-1 - k - p]:
            k += 1
        if k < p:
            continue
        L = k + p
        if L > best_len:
            best_len, best_p = L, p
    return best_len, best_p


def tail_metrics(ids, tail=512, max_period=128, ngram=16):
    x = ids[-tail:]
    if len(x) < ngram + 1:
        return {"n_tail": len(x), "distinct_ratio": 1.0, "max_same_run": len(x),
                "periodic_len": 0, "period": 0, "repeats": 0.0,
                "repeated_16gram_frac": 0.0}
    c = Counter(x)
    max_run = 1
    run = 1
    for a, b in zip(x, x[1:]):
        run = run + 1 if a == b else 1
        max_run = max(max_run, run)
    L, p = periodic_suffix(x, max_period)
    grams = [tuple(x[i:i + ngram]) for i in range(len(x) - ngram + 1)]
    gc = Counter(grams)
    rep = sum(1 for g in grams if gc[g] >= 2) / len(grams)
    return {
        "n_tail": len(x),
        "distinct_ratio": len(c) / len(x),
        "max_same_run": max_run,
        "periodic_len": L,
        "period": p,
        "repeats": (L / p) if p else 0.0,
        "repeated_16gram_frac": rep,
    }


def line_repeat(text_tail):
    lines = [l.strip() for l in text_tail.splitlines() if l.strip()]
    if not lines:
        return 0.0
    c = Counter(lines)
    return sum(1 for l in lines if c[l] >= 2) / len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="name=eval_dir pairs")
    ap.add_argument("--benchmarks", nargs="+", default=["aime24", "aime25", "amc23"])
    ap.add_argument("--tokenizer", default=TOK)
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--max-period", type=int, default=128)
    ap.add_argument("--min-periodic-len", type=int, default=128)
    ap.add_argument("--min-same-run", type=int, default=64)
    ap.add_argument("--min-16gram-frac", type=float, default=0.5)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {"settings": vars(args), "arms": {}}
    examples = []
    for spec in args.runs:
        name, d = spec.split("=", 1)
        d = Path(d)
        arm = {"per_benchmark": {}}
        arm_examples = []
        for b in args.benchmarks:
            f = d / f"{b}.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(l) for l in open(f)]
            ms = []
            for r in rows:
                ids = tok(r["text"], add_special_tokens=False)["input_ids"]
                m = tail_metrics(ids, args.tail, args.max_period)
                m.update({
                    "tokens": int(r.get("tokens", len(ids))),
                    "truncated": bool(r.get("truncated", False)),
                    "correct": r.get("correct"),
                    "boxed": r.get("boxed"),
                    "finish_reason": r.get("finish_reason"),
                    "line_repeat": line_repeat(r["text"][-2000:]),
                })
                m["tail_loop"] = bool(
                    (m["periodic_len"] >= args.min_periodic_len and m["repeats"] >= 3)
                    or m["max_same_run"] >= args.min_same_run
                    or m["repeated_16gram_frac"] >= args.min_16gram_frac)
                m["_text_tail"] = r["text"][-400:]
                m["_index"] = r.get("index"); m["_sample"] = r.get("sample")
                ms.append(m)
                ex = {"arm": name, "benchmark": b, **{
                    k: m[k] for k in ("_index", "_sample", "tokens",
                                      "truncated", "max_same_run",
                                      "periodic_len", "period",
                                      "repeats", "repeated_16gram_frac")},
                    "tail": m["_text_tail"]}
                if m["tail_loop"]:
                    examples.append(ex)
                arm_examples.append(ex)
            def agg(key, q=None):
                a = np.array([m[key] for m in ms], dtype=float)
                return float(np.quantile(a, q)) if q is not None else float(a.mean())
            arm["per_benchmark"][b] = {
                "n": len(ms),
                "trunc_rate": float(np.mean([m["truncated"] for m in ms])),
                "mean_tokens": agg("tokens"),
                "loop_rate": float(np.mean([m["tail_loop"] for m in ms])),
                "same_run_ge32": float(np.mean([m["max_same_run"] >= 32 for m in ms])),
                "periodic_ge128": float(np.mean([m["periodic_len"] >= 128 for m in ms])),
                "periodic_ge256": float(np.mean([m["periodic_len"] >= 256 for m in ms])),
                "distinct_ratio_mean": agg("distinct_ratio"),
                "max_same_run_mean": agg("max_same_run"),
                "max_same_run_p95": agg("max_same_run", 0.95),
                "periodic_len_mean": agg("periodic_len"),
                "periodic_len_p95": agg("periodic_len", 0.95),
                "repeated_16gram_frac_mean": agg("repeated_16gram_frac"),
                "repeated_16gram_frac_p95": agg("repeated_16gram_frac", 0.95),
                "line_repeat_mean": agg("line_repeat"),
                "loop_rate_truncated": (
                    float(np.mean([m["tail_loop"] for m in ms if m["truncated"]]))
                    if any(m["truncated"] for m in ms) else None),
                "loop_rate_finished": (
                    float(np.mean([m["tail_loop"] for m in ms if not m["truncated"]]))),
            }
        arm["examples"] = sorted(
            arm_examples, key=lambda e: (-e["periodic_len"],
                                         -e["repeated_16gram_frac"]))[:args.examples]
        report["arms"][name] = arm
    examples.sort(key=lambda e: (-e["repeated_16gram_frac"], -e["periodic_len"]))
    report["examples"] = examples[:args.examples]
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"{'arm':22s} {'bench':7s} {'n':>4s} {'trunc':>6s} "
          f"{'loop%':>6s} {'run>=32':>7s} {'per>=128':>8s} "
          f"{'16g_rep':>8s} {'distinct':>8s}")
    for name, arm in report["arms"].items():
        for b, r in arm["per_benchmark"].items():
            print(f"{name:22s} {b:7s} {r['n']:4d} {100*r['trunc_rate']:5.1f}% "
                  f"{100*r['loop_rate']:5.1f}% {100*r['same_run_ge32']:6.1f}% "
                  f"{100*r['periodic_ge128']:7.1f}% "
                  f"{r['repeated_16gram_frac_mean']:8.3f} "
                  f"{r['distinct_ratio_mean']:8.3f}")
    print(f"\nwrote {out_path}")
    if examples:
        print("\n=== worst tail examples ===")
        for e in examples[:args.examples]:
            print(f"\n[{e['arm']} {e['benchmark']} q{e['_index']} s{e['_sample']} "
                  f"tokens={e['tokens']} trunc={e['truncated']} "
                  f"same_run={e['max_same_run']} periodic={e['periodic_len']} "
                  f"p={e['period']} 16g={e['repeated_16gram_frac']:.3f}]")
            print(repr(e["tail"][-260:]))


if __name__ == "__main__":
    main()
