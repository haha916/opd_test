#!/usr/bin/env python3
"""Build the held-out DAPO question set for the dstok fork-probe experiment.

Joins the DAPO question universe (``prompts.json``, which carries
``ground_truth``) with the training question set (the ``question_index`` values
inside ``selected_64_train.parquet`` extra_info) and emits a schema-compatible
parquet with ``n_heldout`` held-out questions that ``build_dstok_fixedtraj.py``
can consume directly (prompt messages rendered exactly like the training pool).

Example::

  python scripts/opd/build_dstok_heldout_items.py \
      --train-parquet /nfs100/OPSD_outputs/analysis/dapo_state_pool_20261103_114612/selection_k500/selected_64_train.parquet \
      --out /nfs100/OPSD_outputs/analysis/dstok_forkprobe_20261206/items/heldout64.parquet \
      --n 64 --seed 20261206
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pool-dir",
        default="/nfs100/OPSD_outputs/analysis/dapo_state_pool_20261103_114612",
    )
    ap.add_argument(
        "--train-parquet",
        default="/nfs100/OPSD_outputs/analysis/dapo_state_pool_20261103_114612/"
        "selection_k500/selected_64_train.parquet",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    pool_dir = Path(args.pool_dir)
    prompts = json.load(open(pool_dir / "prompts.json"))
    universe = {p["prompt_index"]: p for p in prompts}
    log(f"question universe: {len(universe)}")

    train_df = pd.read_parquet(args.train_parquet)
    train_q = {int(e["question_index"]) for e in train_df.extra_info}
    log(f"training questions: {len(train_q)}")

    candidates = [p for qi, p in sorted(universe.items()) if qi not in train_q]
    log(f"held-out candidates: {len(candidates)}")
    if len(candidates) < args.n:
        raise SystemExit(
            f"only {len(candidates)} held-out candidates < --n {args.n}"
        )

    rng = np.random.default_rng(args.seed)
    pick = rng.permutation(len(candidates))[: args.n]
    picked = [candidates[i] for i in sorted(pick)]

    # Copy schema details from the training pool so the downstream fixed-traj
    # builder and the training pipeline see an identical frame layout.
    agent_name = train_df.agent_name.iloc[0]
    rows = {
        "data_source": ["dapo_heldout"] * len(picked),
        "ability": ["math"] * len(picked),
        "prompt": [
            np.array([{"role": "user", "content": p["question"]}], dtype=object)
            for p in picked
        ],
        "reward_model": [
            {"ground_truth": p["ground_truth"], "style": "rule-lighteval/MATH_v2"}
            for p in picked
        ],
        "extra_info": [
            {"question_index": int(p["prompt_index"]), "source": "dapo_heldout"}
            for p in picked
        ],
        "agent_name": [agent_name] * len(picked),
    }
    out_df = pd.DataFrame(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path)
    gt_lens = [len(str(p["ground_truth"])) for p in picked]
    log(
        f"wrote {out_path}: {len(out_df)} questions, gt chars min/mean/max="
        f"{min(gt_lens)}/{np.mean(gt_lens):.0f}/{max(gt_lens)}, seed={args.seed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
