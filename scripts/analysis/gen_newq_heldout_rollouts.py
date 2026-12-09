#!/usr/bin/env python
"""Generate student rollouts on questions DISJOINT from the training queries.

Two sets, same sampling protocol as the training pool
(``collect_multiquery_fixed_rollouts.py`` / ``gen_fixed_pool_rollouts_for_model.py``):
T=1.0, top_p=1.0, top_k=-1, max 7168 tokens, stop <|im_end|>/<|endoftext|>,
base student via vLLM.

  --set dapo_newq : the 16 new DAPO questions from
      tasks/heldout_newq_20261209/questions_newq.json (prompt_ids reused
      verbatim -> bit-identical prompt format as training).
  --set evalset   : the 100 benchmark questions (aime24/25+amc23) from
      tasks/heldout_newq_20261209/questions_evalset.json; prompt token ids
      are built here with the base tokenizer via
      ``apply_chat_template(..., add_generation_prompt=True,
      enable_thinking=False)`` -- the same protocol as
      scripts/eval/eval_ckpt_bench.py.

Output rows are compatible with ``scripts/analysis/eval_holdout_position_kl.py``
(``prompt_ids`` / ``response_ids`` keys), plus bookkeeping fields.
Alongside the jsonl this writes ``selected_<set>_all.json`` = identity index
list, so the existing eval script can consume the whole file via
``--data <rollouts> --selected <identity>``.

Requires a GPU image (vLLM).  Path switching across images via env:
  BASE_MODEL   student used for generation
               (default /root/autodl-tmp/models/models/Qwen3-1.7B;
                Colab: /content/models/Qwen3-1.7B)
  EVAL_DATA_DIR / DAPO_PARQUET only needed by select_new_questions.py.

Example:
  python -I scripts/analysis/gen_newq_heldout_rollouts.py \
    --model-path "$BASE_MODEL" \
    --questions tasks/heldout_newq_20261209/questions_newq.json \
    --set dapo_newq --n-samples 4 \
    --out tasks/heldout_newq_20261209/rollouts_dapo_newq.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>
DEFAULT_BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_prompt_ids(item, set_name, tokenizer):
    if set_name == "dapo_newq":
        return list(item["prompt_ids"])
    ids = tokenizer.apply_chat_template(
        item["messages"], tokenize=True, add_generation_prompt=True,
        enable_thinking=False)
    return [int(t) for t in ids]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=None,
                   help="student for generation; default env BASE_MODEL "
                        f"or {DEFAULT_BASE}")
    p.add_argument("--questions", required=True,
                   help="questions_newq.json or questions_evalset.json")
    p.add_argument("--set", dest="set_name", choices=["dapo_newq", "evalset"],
                   required=True)
    p.add_argument("--n-samples", type=int, default=4,
                   help="rollouts per question (evalset default 2)")
    p.add_argument("--max-tokens", type=int, default=7168)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    model_path = args.model_path or os.environ.get("BASE_MODEL") or DEFAULT_BASE
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path = out_path.with_name(
        f"selected_{args.set_name}_all.json")
    if out_path.exists() and sel_path.exists() and not args.force:
        log(f"reuse {out_path} ({out_path.stat().st_size/1e6:.1f} MB); "
            f"delete or --force to regenerate")
        return

    items = json.load(open(args.questions))
    log(f"{len(items)} questions, n_samples={args.n_samples} "
        f"total={len(items) * args.n_samples}")

    if args.set_name == "evalset":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path)
        for it in items:
            it["prompt_ids"] = build_prompt_ids(it, args.set_name, tok)
        max_prompt = max(len(it["prompt_ids"]) for it in items)
        del tok
    else:
        max_prompt = max(len(it["prompt_ids"]) for it in items)

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=model_path, dtype="bfloat16", seed=args.seed,
        max_model_len=max_prompt + args.max_tokens + 64,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        disable_log_stats=True,
    )
    sp = SamplingParams(
        n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
        top_k=-1, max_tokens=args.max_tokens, stop_token_ids=STOP_IDS,
    )
    outs = llm.generate(
        [{"prompt_token_ids": it["prompt_ids"]} for it in items], sp)

    rows = []
    for qi, (it, req) in enumerate(zip(items, outs, strict=True)):
        for si, out in enumerate(req.outputs):
            rows.append({
                "set": args.set_name,
                "qid": it["qid"],
                "bench": it.get("bench"),
                "source_index": it.get("source_index"),
                "ground_truth": it.get("ground_truth"),
                "prompt_ids": it["prompt_ids"],
                "response_ids": [int(t) for t in out.token_ids],
                "text": out.text,
                "finish_reason": out.finish_reason,
                "sample": si,
            })
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(sel_path, "w") as f:
        json.dump(list(range(len(rows))), f)

    lens = [len(r["response_ids"]) for r in rows]
    n_trunc = sum(r["finish_reason"] == "length" for r in rows)
    log(f"rollouts {len(rows)} seqs, tokens {sum(lens)}, "
        f"len mean {np.mean(lens):.0f} max {max(lens)}, truncated {n_trunc} "
        f"({n_trunc/len(rows):.1%}), {time.time()-t0:.0f}s")
    log(f"saved {out_path} + {sel_path}")

    del llm
    gc.collect()
    import torch
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
