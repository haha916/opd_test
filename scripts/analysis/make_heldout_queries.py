#!/usr/bin/env python
"""Pick held-out questions from the 128-prompt pool.

The 16 training questions are the per-cluster representatives stored in
``outputs/diverse_queries_20261109.json``.  For every cluster we take
``--per-cluster`` *other* prompts, so the held-out questions are disjoint from
training but come from the same clustered distribution.

Output format matches ``diverse_queries_20261109.json`` so it can be passed
directly to ``gen_fixed_pool_rollouts_for_model.py`` / the pool collector.

Example:
  python -I scripts/analysis/make_heldout_queries.py \
    --per-cluster 2 --out work/heldout/heldout_queries.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts",
                    default=str(REPO / "outputs/teacher_state_traj_20261109/prompts.pkl"))
    ap.add_argument("--queries",
                    default=str(REPO / "outputs/diverse_queries_20261109.json"))
    ap.add_argument("--per-cluster", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.prompts, "rb") as f:
        prompts = pickle.load(f)
    qinfo = json.load(open(args.queries))
    labels = qinfo["labels"]
    train_idx = {s["prompt_index"] for s in qinfo["selected"]}
    if len(labels) != len(prompts):
        raise SystemExit(f"labels {len(labels)} != prompts {len(prompts)}")

    by_cluster = defaultdict(list)
    for i, lab in enumerate(labels):
        by_cluster[int(lab)].append(i)

    rng = random.Random(args.seed)
    candidates = {}
    for c in sorted(by_cluster):
        pool = [i for i in by_cluster[c] if i not in train_idx]
        rng.shuffle(pool)
        candidates[c] = pool
    selected = []
    used = set()
    for c in sorted(candidates):
        for j in candidates[c][:args.per_cluster]:
            used.add(j)
            selected.append((c, j))
    # Some clusters are singletons (the training representative is the only
    # prompt); fill the target from the remaining candidates so the held-out
    # set keeps the requested size.
    target = args.per_cluster * len(by_cluster)
    if len(selected) < target:
        rest = [(c, j) for c in sorted(candidates) for j in candidates[c]
                if j not in used]
        rng.shuffle(rest)
        selected.extend(rest[:target - len(selected)])
    if len(selected) < target:
        raise SystemExit(f"only {len(selected)} held-out prompts available, "
                         f"requested {target}")

    records = []
    for c, j in selected:
        p = prompts[j]
        records.append({
            "cluster": c,
            "prompt_index": int(j),
            "source_index": int(p["source_index"]),
            "cluster_size": len(by_cluster[c]),
            "text": p["messages"][0]["content"][:300],
        })
    records.sort(key=lambda r: (r["cluster"], r["prompt_index"]))
    selected = records

    out = {"k": len(by_cluster), "selected": selected,
           "labels": labels, "source": "heldout", "seed": args.seed}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"held-out questions: {len(selected)} "
          f"({args.per_cluster}/cluster x {len(by_cluster)} clusters) -> {path}")
    for s in selected:
        print(f"  c{s['cluster']:02d} p{s['prompt_index']:3d} "
              f"{s['text'][:80]}")


if __name__ == "__main__":
    main()
