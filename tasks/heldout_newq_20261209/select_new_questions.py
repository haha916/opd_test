#!/usr/bin/env python
"""Select held-out questions that are DIFFERENT from the 16 training queries.

Two sets are produced (CPU-only, safe on the no-GPU image):

  set A ``dapo_newq``  : 16 new DAPO-Math-17k questions, sampled from
      ``outputs/teacher_state_traj_20261109/prompts.pkl`` (128 candidates)
      EXCLUDING the 16 prompt_index / source_index used by the training pool
      (``outputs/diverse_queries_20261109.json``).  prompt_ids are reused
      verbatim, so the rollout protocol is bit-identical to the training pool.
  set B ``evalset``    : the benchmark questions themselves
      (val_aime24 30 + val_aime25 30 + val_amc23 40 = 100), stored as chat
      messages; prompt_ids are built at generation time with the base
      tokenizer (apply_chat_template, enable_thinking=False), matching
      scripts/eval/eval_ckpt_bench.py.

Outputs (under --out-dir):
  questions_newq.json     16 entries {set,qid,prompt_index,source_index,
                          ground_truth,prompt_ids}
  questions_evalset.json  100 entries {set,qid,bench,row,messages,ground_truth}

Path switching across images (env overrides):
  PROMPTS_PKL    default outputs/teacher_state_traj_20261109/prompts.pkl
  DAPO_PARQUET   default /root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet
                 (Colab: /content/data/grpo_processed/train_opd_5120.parquet)
  EVAL_DATA_DIR  default /root/autodl-tmp/models/datasets/eval_processed/boxed

Example:
  python -I tasks/heldout_newq_20261209/select_new_questions.py \
      --out-dir tasks/heldout_newq_20261209
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
USED_PROMPT_INDEX = [2, 8, 12, 13, 48, 50, 51, 55, 60, 81, 82, 85, 95, 102,
                     120, 126]
TRAIN_SOURCE_INDEX = [116, 463, 2423, 495, 4241, 332, 3701, 4784, 918, 1723,
                      3091, 4583, 1813, 738, 3244, 2427]
EVAL_BENCHES = [("aime24", "val_aime24.parquet"),
                ("aime25", "val_aime25.parquet"),
                ("amc23", "val_amc23.parquet")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-newq", type=int, default=16)
    ap.add_argument("--prompts", default=os.environ.get(
        "PROMPTS_PKL", str(REPO / "outputs/teacher_state_traj_20261109/prompts.pkl")))
    ap.add_argument("--parquet", default=os.environ.get(
        "DAPO_PARQUET",
        "/root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet"))
    ap.add_argument("--eval-data-dir", default=os.environ.get(
        "EVAL_DATA_DIR", "/root/autodl-tmp/models/datasets/eval_processed/boxed"))
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_newq = out_dir / "questions_newq.json"
    f_eval = out_dir / "questions_evalset.json"
    if f_newq.exists() and f_eval.exists() and not args.force:
        print(f"reuse existing {f_newq} / {f_eval} (--force to regenerate)")
        return

    # ---- set A: new DAPO questions --------------------------------------
    prompts = pickle.load(open(args.prompts, "rb"))
    used = set(USED_PROMPT_INDEX)
    train_src = set(TRAIN_SOURCE_INDEX)
    candidates = [q for q in prompts
                  if q["prompt_index"] not in used
                  and q["source_index"] not in train_src]
    print(f"prompt pool {len(prompts)}, excluding {len(used)} training "
          f"prompt_index -> {len(candidates)} candidates")
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(candidates, args.n_newq),
                    key=lambda q: q["prompt_index"])

    df = pd.read_parquet(args.parquet)
    newq = []
    for i, q in enumerate(chosen):
        gt = df.loc[q["source_index"]]["reward_model"]["ground_truth"]
        newq.append({
            "set": "dapo_newq", "qid": i,
            "prompt_index": int(q["prompt_index"]),
            "source_index": int(q["source_index"]),
            "ground_truth": gt,
            "prompt_ids": [int(t) for t in q["prompt_ids"]],
        })
    assert len({r["source_index"] for r in newq}) == len(newq)
    assert not ({r["source_index"] for r in newq} & train_src)
    with open(f_newq, "w") as f:
        json.dump(newq, f, ensure_ascii=False)
    print(f"wrote {f_newq}: {len(newq)} new DAPO questions "
          f"(prompt_index {sorted(r['prompt_index'] for r in newq)})")

    # ---- set B: benchmark questions --------------------------------------
    evalset = []
    for bench, fname in EVAL_BENCHES:
        dfb = pd.read_parquet(Path(args.eval_data_dir) / fname)
        for row_i, (_, row) in enumerate(dfb.iterrows()):
            evalset.append({
                "set": "evalset", "qid": len(evalset),
                "bench": bench, "row": int(row_i),
                "messages": [dict(m) for m in row["prompt"]],
                "ground_truth": row["reward_model"]["ground_truth"],
            })
    with open(f_eval, "w") as f:
        json.dump(evalset, f, ensure_ascii=False)
    per_bench: dict[str, int] = {}
    for r in evalset:
        per_bench[r["bench"]] = per_bench.get(r["bench"], 0) + 1
    print(f"wrote {f_eval}: {len(evalset)} benchmark questions {per_bench}")


if __name__ == "__main__":
    main()
