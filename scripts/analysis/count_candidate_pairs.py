#!/usr/bin/env python
"""Count support/candidate (position, token) pairs for the base student.

Definitions (user-specified 2026-11-22):

    support_i   = {v : p_T(v) > threshold}
    candidate_i = {v in support_i : p_base(v) < threshold}

A candidate is a (position, vocabulary-token) pair, *not* the observed token
position.  One condition position may contribute several candidate pairs.
This script reports, per pool:

  * support pair count and teacher support mass;
  * candidate pair count, its share of support pairs and of support mass;
  * condition positions (>=1 candidate) and candidates per condition position;
  * observed-token candidate positions (the sampled token itself is a
    candidate), which is a strict subset and is much smaller.

Inputs are the union records written by ``train_long_horizon_kl.py``
(student top-K + teacher top-K, full-vocab log-softmax values) and the fp32
teacher top-K record.  The union contains every teacher-support token as long
as the teacher has fewer than K tokens above the threshold at each position;
the script asserts that every support token is found in the union.

Example:
  python -I scripts/analysis/count_candidate_pairs.py \
    --union-npz outputs/long_run_20261112/rkl/step_0001.npz \
    --teacher-allpos outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz \
    --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --selected outputs/multiquery_fixed_20261109/state_diversity/selected_64.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_UNION = REPO / "outputs/long_run_20261112/rkl/step_0001.npz"
DEFAULT_TEACHER = REPO / "outputs/multiquery_fixed_20261109/teacher_allpos_selected64.npz"
DEFAULT_DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
DEFAULT_SELECTED = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-npz", default=str(DEFAULT_UNION),
                    help="base union record: u_ids/u_s_logp/u_t_logp/offsets")
    ap.add_argument("--teacher-allpos", default=str(DEFAULT_TEACHER),
                    help="fp32 teacher top-K record: ids/logp/offsets/lengths")
    ap.add_argument("--data", default=str(DEFAULT_DATA),
                    help="teacher_logp.jsonl, only needed for observed-token stats")
    ap.add_argument("--selected", default=str(DEFAULT_SELECTED),
                    help="selected trajectory indices matching the records")
    ap.add_argument("--threshold", type=float, default=1e-2,
                    help="support/candidate probability threshold (default 1%%)")
    ap.add_argument("--out", default="",
                    help="optional JSON output path")
    args = ap.parse_args()

    logthr = math.log(args.threshold)
    u = np.load(args.union_npz, allow_pickle=False)
    t = np.load(args.teacher_allpos, allow_pickle=False)

    uids = u["u_ids"]
    u_s = u["u_s_logp"].astype(np.float32)
    u_traj = u["traj_indices"]
    u_len = u["lengths"]
    u_off = u["offsets"]
    t_ids = t["ids"]
    t_lp = t["logp"].astype(np.float32)
    t_off = t["offsets"]
    t_len = t["lengths"]

    selected = None
    rows = None
    if args.data and args.selected:
        selected = json.load(open(args.selected))
        rows = [json.loads(line) for line in open(args.data)]

    n_positions = 0
    support_pairs = 0
    candidate_pairs = 0
    condition_positions = 0
    support_mass = 0.0
    candidate_mass = 0.0
    observed_support = 0
    observed_candidate = 0
    missing_support_in_union = 0
    per_condition_counts: list[int] = []

    for k in range(len(u_traj)):
        pi = int(u_traj[k])
        us0 = int(u_off[k])
        L = int(u_len[k])
        ts0 = int(t_off[pi])
        if int(t_len[pi]) != L:
            raise SystemExit(
                f"length mismatch for union segment {k}: union={L} "
                f"teacher_allpos[{pi}]={int(t_len[pi])}"
            )
        urow_ids = uids[us0:us0 + L]
        urow_s = u_s[us0:us0 + L]
        uvalid = urow_ids >= 0
        trow_ids = t_ids[ts0:ts0 + L]
        trow_lp = t_lp[ts0:ts0 + L]
        tvalid = trow_ids >= 0

        support = tvalid & (trow_lp > logthr)
        n_sup = support.sum(1)
        support_pairs += int(n_sup.sum())
        support_mass += float(np.exp(trow_lp[support]).sum())

        candidate = np.zeros_like(support)
        for r in range(L):
            for c in np.where(support[r])[0]:
                vid = int(trow_ids[r, c])
                w = np.where(urow_ids[r] == vid)[0]
                if len(w) == 0:
                    missing_support_in_union += 1
                    continue
                if float(urow_s[r, w[0]]) < logthr:
                    candidate[r, c] = True
        n_cand = candidate.sum(1)
        candidate_pairs += int(n_cand.sum())
        condition_positions += int((n_cand > 0).sum())
        per_condition_counts.extend(n_cand[n_cand > 0].tolist())
        candidate_mass += float(np.exp(trow_lp[candidate]).sum())

        if rows is not None and selected is not None:
            resp = np.asarray(rows[selected[pi]]["response_ids"][:L])
            eq = (urow_ids == resp[:, None]) & uvalid
            found = eq.any(1)
            col = np.where(found, eq.argmax(1), 0)
            student_at_obs = np.where(
                found, urow_s[np.arange(L), col], -np.inf)
            for r in range(L):
                w = np.where(trow_ids[r] == resp[r])[0]
                teacher_at_obs = float(trow_lp[r, w[0]]) if len(w) else -np.inf
                is_support = teacher_at_obs > logthr
                observed_support += int(is_support)
                observed_candidate += int(
                    is_support and float(student_at_obs[r]) < logthr)

        n_positions += L

    if missing_support_in_union:
        raise SystemExit(
            f"{missing_support_in_union} support tokens are missing from the "
            "union record; increase the top-K width or check alignment"
        )

    counts = np.asarray(per_condition_counts, dtype=np.int64)
    result = {
        "inputs": {
            "union_npz": str(args.union_npz),
            "teacher_allpos": str(args.teacher_allpos),
            "threshold": args.threshold,
        },
        "positions": int(n_positions),
        "support_pairs": int(support_pairs),
        "support_mass": float(support_mass),
        "candidate_pairs": int(candidate_pairs),
        "candidate_frac_of_support_pairs": candidate_pairs / max(1, support_pairs),
        "condition_positions": int(condition_positions),
        "condition_frac_of_positions": condition_positions / max(1, n_positions),
        "candidates_per_condition_position": {
            "mean": float(counts.mean()) if counts.size else 0.0,
            "median": float(np.median(counts)) if counts.size else 0.0,
            "p90": float(np.percentile(counts, 90)) if counts.size else 0.0,
            "max": int(counts.max()) if counts.size else 0,
        },
        "candidate_mass": float(candidate_mass),
        "candidate_frac_of_support_mass": candidate_mass / max(support_mass, 1e-12),
        "observed_token_support_positions": int(observed_support),
        "observed_token_candidate_positions": int(observed_candidate),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
