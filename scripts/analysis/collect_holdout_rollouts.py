#!/usr/bin/env python
"""Collect held-out fixed rollouts from questions NEVER seen in training.

The previous "held-out" set (``selected_repl_64.json``) reused the same 16
queries as the fixed-pool training data (only the sampled trajectories
differed), so per-query contamination was still present.  This script builds
a clean held-out set instead:

  * questions come from an eval parquet (default ``val_math500.parquet``) or
    any parquet whose ``prompt`` column uses the verl messages format — never
    from the 16 fixed-pool training queries;
  * rollouts are sampled from the base student with the exact training
    protocol (T=1.0, top_p=1.0, max 7168 tokens, stop <|im_end|>/<|endoftext|>),
    n samples per query (default 4x16 = 64 trajectories, matching the old
    held-out shape).

Output (``--out-dir``):
  rollouts.jsonl   non-empty trajectories (prompt_ids + response_ids + meta),
                   the file to pass to ``eval_holdout_kl.py --data``
  raw_rollouts.jsonl   all rollouts including empty ones (diagnostics)
  selected_64.json     indices into rollouts.jsonl (pass to ``--selected``)
  queries.json         which question rows were used (audit trail)

Teacher log-probs are NOT recorded here: ``eval_holdout_kl.py`` recomputes
full-vocab teacher/student distributions itself.

Example:
  python -I scripts/analysis/collect_holdout_rollouts.py \
    --parquet /root/autodl-tmp/models/datasets/grpo_processed/val_math500.parquet \
    --out-dir outputs/holdout_math500_20261209
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PARQUET = "/root/autodl-tmp/models/datasets/grpo_processed/val_math500.parquet"
BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"
STOP_IDS = [151645, 151643]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", default=PARQUET,
                   help="eval parquet to sample queries from; ignored when "
                        "--queries-json is given")
    p.add_argument("--queries-json", default="",
                   help="query asset as produced by build_holdout_queries.py "
                        "(prompt-disjoint holdout queries); takes precedence "
                        "over --parquet sampling")
    p.add_argument("--model-path", default=BASE,
                   help="student whose rollouts fix the trajectories "
                        "(default: base Qwen3-1.7B, same as training pool)")
    p.add_argument("--n-queries", type=int, default=16)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=7168)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--exclude-indices", default="",
                   help="optional json file listing parquet row indices to skip")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roll_path = out_dir / "rollouts.jsonl"
    raw_path = out_dir / "raw_rollouts.jsonl"
    sel_path = out_dir / "selected_64.json"
    if roll_path.exists() and sel_path.exists() and not args.force:
        log("reuse existing collection")
        return

    from transformers import AutoTokenizer

    if args.queries_json:
        queries = []
        for qi, q in enumerate(json.load(open(args.queries_json))):
            queries.append({
                "query": qi,
                "source_index": int(q["source_index"]),
                "ground_truth": q.get("ground_truth", ""),
                "prompt_ids": [int(t) for t in q["prompt_ids"]],
            })
        log(f"loaded {len(queries)} queries from {args.queries_json}")
    else:
        df = pd.read_parquet(args.parquet)
        exclude = set()
        if args.exclude_indices and Path(args.exclude_indices).exists():
            exclude = set(json.load(open(args.exclude_indices)))
        cand = [i for i in df.index if i not in exclude]
        rng = np.random.RandomState(args.seed)
        chosen = sorted(rng.choice(cand, size=args.n_queries, replace=False))
        log(f"parquet={args.parquet} rows={len(df)} -> {len(chosen)} queries "
            f"(seed={args.seed}, excluded={len(exclude)})")

        tok = AutoTokenizer.from_pretrained(args.model_path)
        queries = []
        for qi, idx in enumerate(chosen):
            row = df.loc[idx]
            messages = [dict(m) for m in row["prompt"]]
            ids = tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False,
            )
            queries.append({
                "query": qi,
                "source_index": int(idx),
                "ground_truth": row["reward_model"]["ground_truth"],
                "prompt_ids": [int(t) for t in ids],
            })
    json.dump(queries, open(out_dir / "queries.json", "w"),
              ensure_ascii=False, indent=1)

    from vllm import LLM, SamplingParams

    t0 = time.time()
    max_prompt = max(len(q["prompt_ids"]) for q in queries)
    llm = LLM(
        model=args.model_path, dtype="bfloat16",
        max_model_len=max_prompt + args.max_tokens + 64,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs, disable_log_stats=True,
    )
    sp = SamplingParams(
        n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
        top_k=-1, max_tokens=args.max_tokens, stop_token_ids=STOP_IDS,
    )
    outs = llm.generate(
        [{"prompt_token_ids": q["prompt_ids"]} for q in queries], sp)
    raw, rows = [], []
    for q, req in zip(queries, outs, strict=True):
        for si, out in enumerate(req.outputs):
            rec = {
                "query": q["query"],
                "prompt_index": q["query"],
                "source_index": q["source_index"],
                "ground_truth": q["ground_truth"],
                "prompt_ids": q["prompt_ids"],
                "response_ids": [int(t) for t in out.token_ids],
                "text": out.text,
                "finish_reason": out.finish_reason,
                "sample": si,
            }
            raw.append(rec)
            if len(rec["response_ids"]) > 0:
                rows.append(rec)
    with open(raw_path, "w") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(roll_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(list(range(len(rows))), open(sel_path, "w"))
    lens = [len(r["response_ids"]) for r in rows]
    log(f"rollouts {len(rows)} seqs (dropped {len(raw) - len(rows)} empty), "
        f"tokens {sum(lens)}, len mean {np.mean(lens):.0f} max {max(lens)}, "
        f"truncated {sum(r['finish_reason'] == 'length' for r in rows)}, "
        f"{time.time() - t0:.0f}s")
    log(f"saved {roll_path} + {sel_path}")


if __name__ == "__main__":
    main()
