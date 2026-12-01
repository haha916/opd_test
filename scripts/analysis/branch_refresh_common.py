#!/usr/bin/env python
"""Shared utilities for the trajectory-refresh branching experiment.

The experiment trains three branches from one mid-training checkpoint:

  A  continue on the original frozen base trajectories
  B  resample the *base* model on the same questions, freeze, then train
  C  resample the *current student* on the same questions, freeze, then train

All branches use full-vocabulary RKL at every response position, token-mean
normalisation, and the same training-token budget.  Absorption is measured as
the decrease of teacher-student KL on a fixed set of frozen rollouts.

This module provides:

  * a top-K union KL estimator matching ``opd_kl_diagnose.topk_pair_metrics``
    (uniform tail floor for tokens outside the top-K supports);
  * forward passes that cache teacher top-K distributions;
  * a cached evaluation pass for a student model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

VOCAB = 151936  # Qwen3 tokenizer vocabulary


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Top-K union KL (same estimator as opd_kl_diagnose.topk_pair_metrics)
# ---------------------------------------------------------------------------

def topk_union_kl(ids_s, lps_s, ids_t, lps_t, vocab=VOCAB):
    """KL(S||T) and KL(T||S) over the union of both top-K supports.

    Tokens outside a model's top-K get a uniform-tail probability
    ``(1 - topK_mass) / (vocab - K)``.

    Args:
        ids_s, ids_t: [R, K] int arrays (both sides must have the same K)
        lps_s, lps_t: [R, K] log-probability arrays
    Returns:
        dict with per-position ``kl_st`` (RKL), ``kl_ts`` (FKL), ``overlap``,
        ``cov_s``, ``cov_t``.
    """
    ids_s = np.asarray(ids_s)
    ids_t = np.asarray(ids_t)
    lps_s = np.asarray(lps_s, dtype=np.float64)
    lps_t = np.asarray(lps_t, dtype=np.float64)
    R, K = ids_s.shape
    if ids_t.shape != (R, K) or lps_s.shape != (R, K) or lps_t.shape != (R, K):
        raise ValueError(f"shape mismatch: {ids_s.shape} {lps_s.shape} "
                         f"{ids_t.shape} {lps_t.shape}")
    valid_s = ids_s >= 0
    valid_t = ids_t >= 0
    lps_s = np.where(valid_s, lps_s, -np.inf)
    lps_t = np.where(valid_t, lps_t, -np.inf)
    ps = np.exp(lps_s)
    pt = np.exp(lps_t)
    cov_s = ps.sum(1).clip(1e-12, 1.0)
    cov_t = pt.sum(1).clip(1e-12, 1.0)
    tail_s = ((1.0 - cov_s).clip(1e-12, None)) / max(1, vocab - K)
    tail_t = ((1.0 - cov_t).clip(1e-12, None)) / max(1, vocab - K)
    log_tail_s = np.log(tail_s)
    log_tail_t = np.log(tail_t)

    match = ((ids_s[:, :, None] == ids_t[:, None, :])
             & valid_s[:, :, None] & valid_t[:, None, :])
    any_s = match.any(2)
    idx_s = match.argmax(2)
    lp_t_for_s = np.where(any_s, np.take_along_axis(lps_t, idx_s, axis=1),
                          log_tail_t[:, None])
    any_t = match.any(1)
    idx_t = match.argmax(1)
    lp_s_for_t = np.where(any_t, np.take_along_axis(lps_s, idx_t, axis=1),
                          log_tail_s[:, None])

    with np.errstate(invalid="ignore"):
        # KL(S||T)
        kl_st = np.where(ps > 0, ps * (lps_s - lp_t_for_s), 0.0).sum(1)
        pt_absent_s = np.where(any_t, 0.0, pt)
        kl_st += (pt_absent_s * (log_tail_s[:, None] - lps_t)).sum(1)
        mass_union_s = ps.sum(1) + pt_absent_s.sum(1)
        kl_st += (1.0 - mass_union_s).clip(0.0, None) * (log_tail_s - log_tail_t)

        # KL(T||S)
        kl_ts = np.where(pt > 0, pt * (lps_t - lp_s_for_t), 0.0).sum(1)
        ps_absent_t = np.where(any_s, 0.0, ps)
        kl_ts += (ps_absent_t * (log_tail_t[:, None] - lps_s)).sum(1)
        mass_union_t = pt.sum(1) + ps_absent_t.sum(1)
        kl_ts += (1.0 - mass_union_t).clip(0.0, None) * (log_tail_t - log_tail_s)

    overlap = any_s.sum(1) / float(K)
    return {"kl_st": kl_st, "kl_ts": kl_ts, "overlap": overlap,
            "cov_s": cov_s, "cov_t": cov_t}


# ---------------------------------------------------------------------------
# Rows / cache I/O
# ---------------------------------------------------------------------------

def load_rows(data, selected=None, max_response=0):
    """Load a rollout jsonl, optionally selecting indices, truncating responses."""
    rows = []
    with open(data) as f:
        for line in f:
            rows.append(json.loads(line))
    if selected is not None:
        sel = json.load(open(selected)) if isinstance(selected, (str, Path)) else selected
        rows = [rows[i] for i in sel]
    out = []
    for r in rows:
        if max_response and len(r.get("response_ids", [])) > max_response:
            r = dict(r)
            r["response_ids"] = r["response_ids"][:max_response]
        if len(r.get("response_ids", [])) > 0:
            out.append(r)
    return out


def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_teacher_cache(path):
    d = np.load(path)
    return {
        "top_ids": d["top_ids"],
        "top_logp": d["top_logp"],
        "tail_logmass": d["tail_logmass"],
        "offsets": d["offsets"],
        "lengths": d["lengths"],
        "topk": int(d["topk"]),
        "vocab": int(d["vocab"]),
    }


# ---------------------------------------------------------------------------
# Teacher top-K caching
# ---------------------------------------------------------------------------

def cache_teacher_topk(model, rows, topk=128, max_response=7168,
                       segment=2048, chunk=128, device="cuda"):
    """Forward the teacher over every row and cache its top-K distribution.

    Returns ``(top_ids, top_logp, tail_logmass, offsets, lengths)`` where
    positions of row ``i`` occupy ``offsets[i]:offsets[i + 1]``.
    """
    n_pos = sum(min(len(r["response_ids"]), max_response) for r in rows)
    top_ids = np.zeros((n_pos, topk), dtype=np.int32)
    top_logp = np.zeros((n_pos, topk), dtype=np.float32)
    tail_logmass = np.zeros(n_pos, dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)

    cur = 0
    with torch.inference_mode():
        for i, row in enumerate(rows):
            resp = row["response_ids"][:max_response]
            rr = len(resp)
            lengths[i] = rr
            offsets[i] = cur
            if rr == 0:
                continue
            prompt = row["prompt_ids"]
            for s0 in range(0, rr, segment):
                s1 = min(rr, s0 + segment)
                L = s1 - s0
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long,
                                   device=device)
                logits = model(input_ids=ids, logits_to_keep=L + 1
                               ).logits[0, :L, :]
                for c0 in range(0, L, chunk):
                    c1 = min(L, c0 + chunk)
                    lp = torch.log_softmax(logits[c0:c1].float(), dim=-1)
                    tv, ti = lp.topk(topk, dim=-1)
                    gi = cur + s0 + c0
                    gj = gi + (c1 - c0)
                    top_ids[gi:gj] = ti.cpu().numpy().astype(np.int32)
                    top_logp[gi:gj] = tv.cpu().numpy().astype(np.float32)
                    cover = tv.exp().sum(-1)
                    tail_logmass[gi:gj] = torch.log(
                        (1.0 - cover).clamp_min(1e-12)).cpu().numpy()
                    del lp, tv, ti, cover
                del ids, logits
            cur += rr
            if (i + 1) % 16 == 0 or i + 1 == len(rows):
                log(f"  teacher cache {i + 1}/{len(rows)} positions={cur}")
    offsets[len(rows)] = cur
    return top_ids, top_logp, tail_logmass, offsets, lengths


# ---------------------------------------------------------------------------
# Cached student evaluation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_prefix_cached(model, rows, cache, chunk=128, segment=2048,
                       device="cuda", collect_positions=True):
    """Evaluate RKL/FKL against a cached teacher on frozen prefixes.

    Returns a dict with per-position arrays (if ``collect_positions``) and
    aggregate means.  The student's own top-K support is computed on the fly
    with the same K as the teacher cache.
    """
    topk = cache["topk"]
    vocab = cache["vocab"]
    offsets = cache["offsets"]
    lengths = cache["lengths"]
    n_pos = int(offsets[-1])
    rkl = np.zeros(n_pos, dtype=np.float32) if collect_positions else None
    fkl = np.zeros(n_pos, dtype=np.float32) if collect_positions else None
    rkl_sum = fkl_sum = 0.0
    n = 0
    for i, row in enumerate(rows):
        rr = int(lengths[i])
        if rr == 0:
            continue
        if rr != len(row["response_ids"]):
            raise ValueError(
                f"row {i}: cache length {rr} != response length "
                f"{len(row['response_ids'])}; prefix jsonl and cache are "
                f"not aligned")
        prompt = row["prompt_ids"]
        for s0 in range(0, rr, segment):
            s1 = min(rr, s0 + segment)
            L = s1 - s0
            ids = torch.tensor([prompt + row["response_ids"][:s1]],
                               dtype=torch.long, device=device)
            logits = model(input_ids=ids, logits_to_keep=L + 1
                           ).logits[0, :L, :]
            for c0 in range(0, L, chunk):
                c1 = min(L, c0 + chunk)
                lp = torch.log_softmax(logits[c0:c1].float(), dim=-1)
                sv, si = lp.topk(topk, dim=-1)
                gi = int(offsets[i]) + s0 + c0
                gj = gi + (c1 - c0)
                m = topk_union_kl(
                    si.cpu().numpy(),
                    sv.cpu().numpy(),
                    cache["top_ids"][gi:gj],
                    cache["top_logp"][gi:gj],
                    vocab=vocab,
                )
                if collect_positions:
                    rkl[gi:gj] = m["kl_st"]
                    fkl[gi:gj] = m["kl_ts"]
                rkl_sum += float(m["kl_st"].sum())
                fkl_sum += float(m["kl_ts"].sum())
                n += m["kl_st"].size
                del lp, sv, si, m
            del ids, logits
        if (i + 1) % 16 == 0 or i + 1 == len(rows):
            log(f"  student eval {i + 1}/{len(rows)}")
    out = {
        "rkl_mean": rkl_sum / max(n, 1),
        "fkl_mean": fkl_sum / max(n, 1),
        "n_positions": int(n),
        "topk": topk,
    }
    if collect_positions:
        out["rkl"] = rkl
        out["fkl"] = fkl
        out["offsets"] = offsets
        out["lengths"] = lengths
    return out


def eval_config_specs(specs):
    """Parse ``name=prefix.jsonl::cache.npz`` specs for the trainer."""
    out = []
    for spec in specs or []:
        name, rest = spec.split("=", 1)
        prefix, cache = rest.split("::", 1)
        out.append({"name": name, "prefix": prefix, "cache": cache})
    return out
