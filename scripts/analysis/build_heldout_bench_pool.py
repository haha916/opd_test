#!/usr/bin/env python
"""Build a problem-disjoint held-out pool from eval-benchmark problems.

Motivation: the previous held-out set (``selected_repl_64.json``) reuses the
SAME 16 training queries (only different trajectories).  This script builds a
held-out pool whose PROBLEMS come from the external eval benchmarks
(MATH-500 / AIME / AMC / Minerva boxed parquets), i.e. problems never seen in
any training trajectory, while keeping the generation protocol identical to
``collect_multiquery_fixed_rollouts.py``:

  1. stratified-sample benchmark problems (dedup-checked against DAPO train);
  2. vLLM rollouts from the student base: n samples/query, T=1.0, top_p=1.0,
     max 7168 tokens, stop on <|im_end|>/<|endoftext|>;
  3. teacher per-token log-probs for every response position.

Outputs (default ``outputs/heldout_bench_20261209/``):
  queries.json        sampled problems + prompt_ids + ground_truth
  rollouts.jsonl      raw student rollouts
  teacher_logp.jsonl  rows identical in schema to the 20261109 pool, plus
                      a ``benchmark`` field; empty responses dropped
  heldout_selected_64.json   k per query, seed 0 (mirrors repl64's 4/query)

Stages are idempotent; pass --force to rebuild a stage.

Example:
  python -I scripts/analysis/build_heldout_bench_pool.py --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_BENCH = Path("/root/autodl-tmp/models/datasets/eval_processed/boxed")
DAPO_TRAIN = Path("/root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet")
DAPO_FULL = Path("/root/autodl-tmp/models/datasets/DAPO-Math-17k/data/dapo-math-17k-dedup.parquet")
BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"
OUT = REPO_ROOT / "outputs/heldout_bench_20261209"

# default stratified sampling: 16 problems
STRATA = {"math500": 8, "aime24": 2, "aime25": 2, "amc23": 2, "minerva": 2}
STOP_IDS = [151645, 151643]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


BOILER_RE = re.compile(
    r"let'?s think step by step.*?\\boxed\{.*?\}\.?", re.IGNORECASE | re.DOTALL)


def norm_text(s: str) -> str:
    # strip the shared instruction boilerplate before comparing problem bodies
    s = BOILER_RE.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def user_body(row) -> str:
    """Concatenate all user-message content (problem body, no boilerplate)."""
    return " ".join(str(m.get("content")) for m in row["prompt"]
                    if str(m.get("role")) == "user")


def stage_queries(args) -> None:
    out = Path(args.out_dir) / "queries.json"
    if out.exists() and not args.force:
        log(f"reuse {out}")
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)

    # normalized training-problem text for the dedup check
    ref_norms: list[str] = []
    for p in (args.dapo_train, args.dapo_full):
        if not Path(p).exists():
            log(f"WARN: dedup reference missing, skip: {p}")
            continue
        df = pd.read_parquet(p)
        for _, row in df.iterrows():
            ref_norms.append(norm_text(user_body(row)))
        log(f"dedup ref {Path(p).name}: {len(df)} problems, "
            f"{len(ref_norms)} normalized user texts")

    rng = np.random.default_rng(args.seed)
    chosen, seen_norms = [], set()

    def problem_norm(row) -> str:
        return norm_text(user_body(row))

    for bench, k in args.strata.items():
        path = Path(args.eval_bench) / f"val_{bench}.parquet"
        df = pd.read_parquet(path)
        order = rng.permutation(len(df))
        got = 0
        skipped_dedup = skipped_dup = 0
        for idx in order:
            if got >= k:
                break
            row = df.iloc[int(idx)]
            msgs = [{"role": str(m["role"]), "content": str(m["content"])}
                    for m in row["prompt"]]
            pnorm = problem_norm(row)
            if not pnorm:
                continue
            if len(pnorm) >= 40 and any(
                    min(len(r), len(pnorm)) >= 40
                    and (pnorm in r or r in pnorm)
                    for r in ref_norms):
                skipped_dedup += 1
                continue
            if pnorm in seen_norms:
                skipped_dup += 1
                continue
            ids = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True,
                enable_thinking=False)
            gt = row["reward_model"]["ground_truth"]
            chosen.append({
                "query": len(chosen),
                "cluster": bench,
                "bench_index": int(idx),
                "source_index": f"{bench}:{int(idx)}",
                "ground_truth": str(gt),
                "messages": msgs,
                "prompt_ids": [int(t) for t in ids],
                "text": msgs[-1]["content"],
            })
            seen_norms.add(pnorm)
            got += 1
        log(f"{bench}: picked {got}/{k} (dedup-skip {skipped_dedup}, "
            f"intra-dup {skipped_dup})")
    if len(chosen) != sum(args.strata.values()):
        raise SystemExit(f"only sampled {len(chosen)} problems, "
                         f"wanted {sum(args.strata.values())}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "protocol": {"n_samples": args.n_samples, "temperature": 1.0,
                     "top_p": 1.0, "max_tokens": args.max_tokens,
                     "stop_token_ids": STOP_IDS, "seed": args.seed},
        "strata": args.strata,
        "dedup_refs": [str(args.dapo_train), str(args.dapo_full)],
        "selected": chosen,
    }, ensure_ascii=False, indent=1))
    log(f"wrote {out} ({len(chosen)} problems)")


def load_queries(args):
    qpath = Path(args.out_dir) / "queries.json"
    if not qpath.exists():
        raise SystemExit(f"run --stage queries first ({qpath} missing)")
    return json.loads(qpath.read_text())["selected"]


def stage_rollouts(args) -> None:
    out = Path(args.out_dir) / "rollouts.jsonl"
    if out.exists() and not args.force:
        log(f"reuse {out}")
        return
    queries = load_queries(args)
    log(f"model={args.model_path} queries={len(queries)} "
        f"n_samples={args.n_samples}")

    from vllm import LLM, SamplingParams

    t0 = time.time()
    max_prompt = max(len(q["prompt_ids"]) for q in queries)
    llm = LLM(
        model=args.model_path, dtype="bfloat16", seed=args.seed,
        max_model_len=max_prompt + args.max_tokens + 64,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        disable_log_stats=True,
    )
    sp = SamplingParams(
        n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
        top_k=-1, max_tokens=args.max_tokens, stop_token_ids=STOP_IDS)
    outs = llm.generate(
        [{"prompt_token_ids": q["prompt_ids"]} for q in queries], sp)
    rows = []
    for qi, (q, req) in enumerate(zip(queries, outs, strict=True)):
        for si, o in enumerate(req.outputs):
            rows.append({
                "query": qi, "cluster": q["cluster"],
                "prompt_index": q["query"], "source_index": q["source_index"],
                "ground_truth": q["ground_truth"],
                "prompt_ids": q["prompt_ids"],
                "response_ids": [int(t) for t in o.token_ids],
                "text": o.text, "finish_reason": o.finish_reason,
                "sample": si,
            })
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["response_ids"]) for r in rows]
    log(f"rollouts {len(rows)} seqs, tokens {sum(lens)}, "
        f"len mean {np.mean(lens):.0f} max {max(lens)}, "
        f"truncated {sum(r['finish_reason']=='length' for r in rows)}, "
        f"{time.time()-t0:.0f}s")
    del llm
    gc.collect()
    import torch
    torch.cuda.empty_cache()


def stage_teacher(args) -> None:
    out = Path(args.out_dir) / "teacher_logp.jsonl"
    if out.exists() and not args.force:
        log(f"reuse {out}")
        return
    roll_path = Path(args.out_dir) / "rollouts.jsonl"
    rows = [json.loads(line) for line in open(roll_path)]
    rows = [r for r in rows if len(r["response_ids"]) > 0]
    log(f"non-empty rollouts: {len(rows)}")

    import torch
    from transformers import AutoModelForCausalLM

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_path, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="flash_attention_2",
    ).eval()
    n = len(rows)
    t0 = time.time()
    with open(out, "w") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            ids = torch.tensor([r["prompt_ids"] + r["response_ids"]],
                               dtype=torch.long, device="cuda")
            rr = len(r["response_ids"])
            logits = teacher(input_ids=ids, logits_to_keep=rr + 1
                             ).logits[0, :rr, :]
            lq = torch.log_softmax(logits.float(), dim=-1)
            y = torch.tensor(r["response_ids"], dtype=torch.long,
                             device="cuda")
            tl = lq.gather(1, y[:, None]).squeeze(1)
            rec = dict(r)
            rec["teacher_logp"] = tl.cpu().numpy().astype(np.float32).tolist()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            del ids, logits, lq, y, tl
            if i % 64 == 0:
                log(f"  teacher logp {i + 1}/{n}")
                torch.cuda.empty_cache()
    log(f"teacher pass done: {time.time()-t0:.0f}s -> {out}")
    del teacher
    gc.collect()
    torch.cuda.empty_cache()


def stage_select(args) -> None:
    logp_path = Path(args.out_dir) / "teacher_logp.jsonl"
    rows = [json.loads(line) for line in open(logp_path)]
    by_q: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_q.setdefault(r["query"], []).append(i)
    rng = np.random.default_rng(args.seed)
    sel = []
    for q in sorted(by_q):
        idx = sorted(by_q[q])
        k = min(args.select_k, len(idx))
        sel.extend(sorted(rng.choice(idx, size=k, replace=False).tolist()))
    out = Path(args.out_dir) / f"heldout_selected_{len(sel)}.json"
    out.write_text(json.dumps(sel))
    per_q = {q: sum(1 for i in sel if rows[i]["query"] == q)
             for q in sorted(by_q)}
    log(f"wrote {out}: {len(sel)} trajectories, "
        f"per-query {sorted(set(per_q.values()))}, "
        f"positions {sum(min(len(rows[i]['response_ids']), args.max_response) for i in sel)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["queries", "rollouts", "teacher",
                                       "select", "all"], default="all")
    p.add_argument("--out-dir", default=str(OUT))
    p.add_argument("--model-path", default=BASE,
                   help="student base generating the rollouts")
    p.add_argument("--teacher-path", default=TEACHER)
    p.add_argument("--eval-bench", default=str(EVAL_BENCH))
    p.add_argument("--dapo-train", default=str(DAPO_TRAIN))
    p.add_argument("--dapo-full", default=str(DAPO_FULL))
    p.add_argument("--strata", nargs="+",
                   default=[f"{k}={v}" for k, v in STRATA.items()])
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--select-k", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=7168)
    p.add_argument("--max-response", type=int, default=7168)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    args.strata = {kv.split("=")[0]: int(kv.split("=")[1])
                   for kv in args.strata}

    stages = ["queries", "rollouts", "teacher", "select"]
    if args.stage != "all":
        stages = [args.stage]
    for st in stages:
        log(f"=== stage {st} ===")
        {"queries": stage_queries, "rollouts": stage_rollouts,
         "teacher": stage_teacher, "select": stage_select}[st](args)


if __name__ == "__main__":
    main()
