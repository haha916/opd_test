#!/usr/bin/env python
"""Cache teacher top-K distributions on a frozen prefix set.

Input is a rollout jsonl with ``prompt_ids`` / ``response_ids``.  Optionally a
``--selected`` index list restricts to a subset (the training pool uses this).
The aligned frozen jsonl (responses truncated to ``--max-response``) is written
next to the cache so evaluation can reuse exactly the same rows.

Cache arrays (ragged, flattened over positions):
  top_ids       [N_pos, K] int32
  top_logp      [N_pos, K] float32
  tail_logmass  [N_pos]    float32   log(1 - sum_topK p_T)
  offsets       [N_row+1]  int64
  lengths       [N_row]    int32
  topk, vocab   scalars

Example:
  python -I scripts/analysis/cache_teacher_topk.py \
    --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --selected outputs/multiquery_fixed_20261109/state_diversity/selected_64.json \
    --out-jsonl work/prefixes/train_prefix.jsonl \
    --out-cache work/prefixes/train_prefix_teacher_top128.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from branch_refresh_common import (  # noqa: E402
    VOCAB,
    cache_teacher_topk,
    load_rows,
    log,
    write_rows,
)


def load_model(path, device):
    from transformers import AutoModelForCausalLM

    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        kwargs["attn_implementation"] = "flash_attention_2"
    else:
        kwargs["device_map"] = {"": "cpu"}
        kwargs["attn_implementation"] = "sdpa"
    m = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
    m.requires_grad_(False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--selected", default="",
                    help="optional JSON list of row indices")
    ap.add_argument("--out-jsonl", required=True,
                    help="aligned frozen prefix jsonl (truncated responses)")
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--teacher-path", required=True)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_jsonl = Path(args.out_jsonl)
    out_cache = Path(args.out_cache)
    if out_cache.exists() and out_jsonl.exists() and not args.force:
        log(f"reuse {out_cache}")
        return
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_cache.parent.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data, args.selected or None,
                     max_response=args.max_response)
    log(f"rows={len(rows)} positions={sum(len(r['response_ids']) for r in rows)}")
    write_rows(rows, out_jsonl)

    log(f"loading teacher {args.teacher_path}")
    teacher = load_model(args.teacher_path, args.device)
    t0 = time.time()
    top_ids, top_logp, tail_logmass, offsets, lengths = cache_teacher_topk(
        teacher, rows, topk=args.topk, max_response=args.max_response,
        segment=args.segment, chunk=args.chunk, device=args.device)
    np.savez_compressed(
        out_cache,
        top_ids=top_ids,
        top_logp=top_logp,
        tail_logmass=tail_logmass,
        offsets=offsets,
        lengths=lengths,
        topk=np.int64(args.topk),
        vocab=np.int64(VOCAB),
    )
    log(f"saved {out_cache} ({out_cache.stat().st_size / 1e6:.1f} MB) "
        f"in {time.time() - t0:.0f}s")
    log(f"saved {out_jsonl} ({len(rows)} rows)")

    del teacher
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
