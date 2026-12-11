#!/usr/bin/env python
"""Cleanliness self-check for the dynmixed clean-heldout run (20261211).

Checks, with FAIL hard-exit on any overlap:
  1. restdisjoint16 (shared with mass/zeroconf mirrors) vs OPD-5120 prompt
     ban — normalized user-content keys, 0/16 expected;
  2. restdisjoint16 vs the 16 fixed-pool TRAINING queries, two independent
     criteria: exact prompt_ids match AND decoded normalized user text;
  3. bench-pool 16 questions vs DAPO (train_opd_5120 + DAPO-Math-17k full)
     text dedup — same normalization as build_heldout_bench_pool.py;
  4. trajectory inventory: counts, positions, truncation flags.

NOTE: `query` / `source_index` fields are ordinals, not text — cross-asset
question comparison MUST use prompt_ids or decoded user text.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"
DAPO_TRAIN = Path("/root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet")
DAPO_FULL = Path("/root/autodl-tmp/models/datasets/DAPO-Math-17k/data/dapo-math-17k-dedup.parquet")

BOILER_RE = re.compile(
    r"let'?s think step by step.*?\\boxed\{.*?\}\.?", re.IGNORECASE | re.DOTALL)


def norm_text(s: str) -> str:
    s = BOILER_RE.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def user_body(prompt) -> str:
    return " ".join(str(m.get("content")) for m in prompt
                    if str(m.get("role")) == "user")


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def decoded_user_text(prompt_ids) -> str:
    """Decode nothink prompt_ids and extract the user message body."""
    from transformers import AutoTokenizer

    if not hasattr(decoded_user_text, "_tok"):
        decoded_user_text._tok = AutoTokenizer.from_pretrained(BASE)
    text = decoded_user_text._tok.decode(prompt_ids)
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.DOTALL)
    return m.group(1) if m else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rest-dir",
                    default=str(REPO / "outputs/holdout_restdisjoint_20261211"))
    ap.add_argument("--pool-queries", default="")
    args = ap.parse_args()
    rest = Path(args.rest_dir)

    ok = 0

    # ---- 1) restdisjoint16 vs OPD-5120 ban -------------------------------
    import pandas as pd

    qs = json.loads((rest / "queries.json").read_text())
    for q in qs:  # shared asset has no text field: decode prompt_ids
        q.setdefault("text", decoded_user_text(q["prompt_ids"]))
    opd = pd.read_parquet(DAPO_TRAIN)
    banned = {norm_text(user_body([dict(m) for m in row["prompt"]]))
              for _, row in opd.iterrows()}
    hits = [q["prompt_index"] for q in qs
            if norm_text(q["text"]) and norm_text(q["text"]) in banned]
    print(f"[1] OPD-5120 rows={len(opd)} unique ban keys={len(banned)}; "
          f"restdisjoint16 overlap={len(hits)}/16")
    if hits:
        fail(f"restdisjoint16 overlaps OPD-5120: {hits}")
    ok += 1

    # ---- 2) restdisjoint16 vs training 16 queries (two criteria) ---------
    tf = REPO / "outputs/multiquery_fixed_20261109/rollouts.jsonl"
    tids, ttexts = set(), set()
    for line in open(tf):
        r = json.loads(line)
        tids.add(tuple(r["prompt_ids"]))
        ttexts.add(norm_text(r.get("text", "")))
    by_ids = [q["prompt_index"] for q in qs
              if tuple(q["prompt_ids"]) in tids]
    by_txt = [q["prompt_index"] for q in qs if norm_text(q["text"]) in ttexts]
    print(f"[2] training 16 queries: overlap by prompt_ids={len(by_ids)}/16, "
          f"by user text={len(by_txt)}/16")
    if by_ids or by_txt:
        fail(f"restdisjoint16 overlaps training queries: ids={by_ids} txt={by_txt}")
    ok += 1

    # ---- 3) rollouts inventory -------------------------------------------
    rows = [json.loads(l) for l in open(rest / "rollouts.jsonl")]
    sel = json.loads((rest / "selected_64.json").read_text())
    per_q = {}
    for i in sel:
        per_q[rows[i]["query"]] = per_q.get(rows[i]["query"], 0) + 1
    lens = [len(rows[i]["response_ids"]) for i in sel]
    trunc = sum(rows[i]["finish_reason"] == "length" for i in sel)
    print(f"[3] rollouts={len(rows)} selected={len(sel)} per-query={sorted(set(per_q.values()))} "
          f"positions={sum(lens)} trunc={trunc} len mean={np.mean(lens):.0f}")
    if len(sel) != 64 or len(qs) != 16:
        fail(f"expected 16q/64traj, got {len(qs)}q/{len(sel)}traj")
    if trunc > 1:
        fail(f"too many truncated rollouts: {trunc}")
    ok += 1

    # ---- 4) bench-pool questions vs DAPO dedup ---------------------------
    if args.pool_queries:
        ref_norms = []
        for p in (DAPO_TRAIN, DAPO_FULL):
            df = pd.read_parquet(p)
            for _, row in df.iterrows():
                ref_norms.append(norm_text(user_body(row["prompt"])))
        pool = json.loads(Path(args.pool_queries).read_text())["selected"]
        hits = []
        for q in pool:
            pn = norm_text(q["text"])
            if len(pn) >= 40 and any(min(len(r), len(pn)) >= 40
                                     and (pn in r or r in pn)
                                     for r in ref_norms):
                hits.append(q["query"])
        print(f"[4] bench-pool questions={len(pool)} vs DAPO refs={len(ref_norms)}: "
              f"overlap={len(hits)}")
        if hits:
            fail(f"bench-pool overlaps DAPO: {hits}")
        ok += 1

    print(f"SELF-CHECK PASS ({ok}/4 checks)")


if __name__ == "__main__":
    main()
