#!/usr/bin/env python
"""Probe the gradient cosine between RKL and FKL at pool positions.

Question (2026-12-04): do the RKL and FKL optimization directions conflict in
parameter space?  Existing function-space signs: the ``sum_rkl_fkl`` arm
leaves ~32% more FKL residual at the same 760 trained positions than the pure
``double_fkl`` arm, and its spillover to top1-mismatched positions is ~0.11
lower with identical FKL coverage.  This probe measures the direct quantity:
cos(grad RKL, grad FKL) of the base student at sampled positions.

Loss forms are identical to ``train_fixed_pool_position_mask_loss.py``:
  rkl_pos = sum_j ps_j (lps_j - lpt_j)
  fkl_pos = sum_j pt_j (lpt_j - lps_j)
computed from full-vocab log-softmaxes at one position (logits_to_keep=1,
last-logit convention, same as the trainer/eval scripts).

Strata: full-vocab-entropy quadrant x student-teacher top1match, sampled from
the shared pool; HL/LH strata are additionally split by whether the position
belongs to the mixed 760 trained set.  For every stratum the script also
reports the cosine of the SUMMED gradients over its sampled positions, which
approximates the conflict a mixed-loss batch would actually follow.

Example (needs a GPU instance; ~5-10 min):
  python -I scripts/analysis/probe_rkl_fkl_grad_cos.py \
    --out-dir outputs/grad_cos_probe_20261204
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "/root/autodl-tmp/models/models/Qwen3-1.7B"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"
POS_NPZ = REPO / "tasks/sum_rkl_fkl_20261203/positions_mixed.npz"
FEAT_NPZ = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"
REGIONS = ["HH", "HL", "LH", "LL"]


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=str(BASE))
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--positions-npz", default=str(POS_NPZ))
    ap.add_argument("--features-npz", default=str(FEAT_NPZ))
    ap.add_argument("--n-per-stratum", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    pz = load_npz(args.positions_npz)
    feat = load_npz(args.features_npz)
    assert np.array_equal(pz["traj"], feat["traj"]) and \
        np.array_equal(pz["pos"], feat["pos"])

    hs = pz["hs"].astype(np.float64)
    ht = pz["ht"].astype(np.float64)
    match = feat["top1match_base"].astype(bool)
    trained = pz["mix_common_760"].astype(bool)
    sh, th = hs > 1.0, ht > 1.0
    quads = {"HH": sh & th, "HL": sh & ~th, "LH": ~sh & th, "LL": ~sh & ~th}

    # stratified sample: quadrant x match, HL/LH split by trained-in-760
    samples = []  # (traj_idx, pos, region, mval, in760)
    for r in REGIONS:
        for m in (True, False):
            base_mask = quads[r] & (match == m)
            for grp, gmask in (("trained", base_mask & trained),
                               ("other", base_mask & ~trained)):
                idx = np.flatnonzero(gmask)
                if len(idx) == 0:
                    continue
                k = min(args.n_per_stratum, len(idx))
                take = rng.sample(range(len(idx)), k)
                for i in take:
                    t, p = int(pz["traj"][idx[i]]), int(pz["pos"][idx[i]])
                    n_resp = min(len(rows[t]["response_ids"]), 7168)
                    if p >= n_resp:
                        continue
                    ids = rows[t]["prompt_ids"] + rows[t]["response_ids"][:p]
                    if len(ids) + 1 > args.max_tokens:
                        continue
                    samples.append((t, p, ids, r, m, grp))
    log(f"sampling {len(samples)} positions "
        f"(n_per_stratum={args.n_per_stratum})")

    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]

    # Per-stratum summed grads live in CPU fp32 buffers; only one stratum is
    # resident at a time (samples are contiguous by stratum).  Per-position
    # dot/norms are reduced per-tensor on GPU — a full fp32 flat of the 1.7B
    # grads is ~6.8GB x3 and OOMs a 32GB card.
    offsets, off = [], 0
    for p_ in params:
        offsets.append((off, p_.numel()))
        off += p_.numel()
    total = off

    agg = {}  # stratum key -> (cos_aggregate, list of recs indices)
    recs = []
    cur_key, sr, sf, cur_idx = None, None, None, None

    def finalize_stratum():
        agg[cur_key] = (float((sr * sf).sum() /
                              (sr.norm() * sf.norm()).clamp_min(1e-12)),
                        cur_idx)

    for i, (t, p, ids, r, m, grp) in enumerate(samples):
        key = f"{r}|match={int(m)}|{grp}"
        if key != cur_key:
            if cur_key is not None:
                finalize_stratum()
                del sr, sf
            sr = torch.zeros(total, dtype=torch.float32)
            sf = torch.zeros(total, dtype=torch.float32)
            cur_key, cur_idx = key, []
        input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.no_grad():
            lt = teacher(input_ids=input_ids,
                         logits_to_keep=1).logits[0, -1, :]
        ls_out = student(input_ids=input_ids, logits_to_keep=1).logits[0, -1, :]
        lpt = F.log_softmax(lt.float(), dim=-1)
        lps = F.log_softmax(ls_out.float(), dim=-1)
        ps, pt = lps.exp(), lpt.exp()
        rkl = (ps * (lps - lpt)).sum()
        fkl = (pt * (lpt - lps)).sum()

        g_r = torch.autograd.grad(rkl, params, retain_graph=True)
        g_f = torch.autograd.grad(fkl, params)
        dot = torch.zeros((), device="cuda")
        nr = torch.zeros((), device="cuda")
        nf = torch.zeros((), device="cuda")
        for (o, n), a, b in zip(offsets, g_r, g_f):
            af, bf = a.reshape(-1).float(), b.reshape(-1).float()
            dot += (af * bf).sum()
            nr += (af * af).sum()
            nf += (bf * bf).sum()
            sr[o:o + n] += af.to("cpu", torch.float32)
            sf[o:o + n] += bf.to("cpu", torch.float32)
            del af, bf
        cos = float(dot / (nr.sqrt() * nf.sqrt()).clamp_min(1e-12))
        recs.append({
            "region": r, "top1match": m, "trained": grp == "trained",
            "traj": t, "pos": p, "rkl": float(rkl), "fkl": float(fkl),
            "cos": cos,
            "gnorm_rkl": float(nr.sqrt()), "gnorm_fkl": float(nf.sqrt()),
        })
        cur_idx.append(i)

        student.zero_grad(set_to_none=True)
        del input_ids, lt, ls_out, lpt, lps, ps, pt, g_r, g_f
        if (i + 1) % 25 == 0:
            torch.cuda.empty_cache()
            log(f"  {i+1}/{len(samples)} last cos={cos:+.3f}")
    if cur_key is not None:
        finalize_stratum()
        del sr, sf

    fields = ["region", "top1match", "trained", "traj", "pos", "rkl", "fkl",
              "cos", "gnorm_rkl", "gnorm_fkl"]
    with open(out / "grad_cos_positions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)

    summary = []
    for stratum, (cos_agg, rec_idx) in agg.items():
        r, m, grp = stratum.split("|")
        sub = [recs[i] for i in rec_idx]
        cos_list = [x["cos"] for x in sub]
        summary.append({
            "stratum": stratum, "region": r, "top1match": m, "trained": grp,
            "n": len(sub), "cos_mean": float(np.mean(cos_list)),
            "cos_median": float(np.median(cos_list)),
            "frac_neg": float(np.mean([c < 0 for c in cos_list])),
            "cos_aggregate": cos_agg,
            "gnorm_rkl_mean": float(np.mean([x["gnorm_rkl"] for x in sub])),
            "gnorm_fkl_mean": float(np.mean([x["gnorm_fkl"] for x in sub])),
            "rkl_mean": float(np.mean([x["rkl"] for x in sub])),
            "fkl_mean": float(np.mean([x["fkl"] for x in sub])),
        })
    with open(out / "grad_cos_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    (out / "summary.json").write_text(json.dumps(
        {"args": vars(args), "summary": summary, "n_positions": len(recs)},
        indent=2))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
