#!/usr/bin/env python3
"""Free-generation accuracy on the held-out DAPO questions (dstok fork-probe).

Generates freely (thinking mode, temperature 1.0) from a merged checkpoint on
the held-out prefix question set and scores with the repo math_reward against
the parquet ground truth.  Writes a JSON with overall + per-question accuracy
so arms can be compared question-paired.

Example::

  CUDA_VISIBLE_DEVICES=0 python scripts/eval/eval_dstok_heldout_acc.py \
      --model /nfs100/OPSD_outputs/analysis/dstok_forkprobe_20261206/merged/mid/a_step45 \
      --items /nfs100/OPSD_outputs/analysis/dstok_forkprobe_20261206/prefix_mid/selected_64_dstok_think.parquet \
      --out /nfs100/OPSD_outputs/analysis/dstok_forkprobe_20261206/acc/mid_a45.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_math_reward(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "math_reward", repo_root / "src" / "rewards" / "math_reward.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_score


def max_phrase_repeat(text: str, phrase: int = 20) -> int:
    words = text.split()
    n = len(words)
    if n < 200:
        return 0
    grams = {}
    for i in range(0, n - phrase, 10):
        key = " ".join(words[i : i + phrase])
        grams[key] = grams.get(key, 0) + 1
    return max(grams.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True, help="held-out parquet with fixed_prompt_ids + reward_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    compute_score = load_math_reward(repo_root)

    df = pd.read_parquet(args.items)
    log(f"{len(df)} held-out questions from {args.items}")

    prompt_ids = [[int(x) for x in row.fixed_prompt_ids] for row in df.itertuples()]
    gts = [row.reward_model["ground_truth"] for row in df.itertuples()]
    q_idx = [int(row.extra_info.get("question_index", i)) for i, row in enumerate(df.itertuples())]

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max(len(p) for p in prompt_ids) + args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        disable_log_stats=True,
    )
    prompts = [TokensPrompt(prompt_token_ids=p) for p in prompt_ids]
    samplings = [
        SamplingParams(
            n=args.n,
            temperature=args.temperature,
            top_p=1.0,
            max_tokens=args.max_tokens,
            seed=args.seed + i,
        )
        for i in range(len(prompts))
    ]
    log(f"generating n={args.n} free rollouts per question")
    t0 = time.time()
    outputs = llm.generate(prompts, samplings, use_tqdm=True)
    log(f"generation done in {time.time() - t0:.1f}s")

    per_question = []
    all_scores: list[float] = []
    n_boxed = 0
    n_trunc = 0
    n_loop = 0
    charlens: list[int] = []
    for qi, (gt, out) in enumerate(zip(gts, outputs)):
        scores = []
        for sample in out.outputs:
            text = sample.text
            scores.append(float(compute_score(text, gt)))
            n_boxed += "\\boxed" in text
            n_trunc += sample.finish_reason == "length"
            n_loop += max_phrase_repeat(text) >= 6
            charlens.append(len(text))
        all_scores.extend(scores)
        per_question.append(
            {"question_index": q_idx[qi], "acc": float(np.mean(scores)), "scores": scores}
        )

    n_samples = len(all_scores)
    result = {
        "model": args.model,
        "items": args.items,
        "n_questions": len(df),
        "n_per_question": args.n,
        "n_samples": n_samples,
        "acc": float(np.mean(all_scores)),
        "acc_sem": float(np.std(all_scores) / np.sqrt(n_samples)),
        "q_acc_mean": float(np.mean([q["acc"] for q in per_question])),
        "boxed_rate": n_boxed / n_samples,
        "truncated_rate": n_trunc / n_samples,
        "loop_rate": n_loop / n_samples,
        "charlen_mean": float(np.mean(charlens)),
        "per_question": per_question,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    log(
        f"acc={100 * result['acc']:.2f} (q-mean {100 * result['q_acc_mean']:.2f}) "
        f"n={n_samples} | boxed {result['boxed_rate']:.3f} | trunc {result['truncated_rate']:.3f} "
        f"| loop {result['loop_rate']:.3f} | charlen {result['charlen_mean']:.0f}"
    )
    print(f"HELDOUT_ACC {100 * result['acc']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
