#!/usr/bin/env python
"""Trajectory probe: gradient-cos curve + dTheta projection onto RKL/FKL dirs.

Two questions (2026-12-04, follow-up to outputs/grad_cos_probe_20261204):
  A) does cos(grad RKL, grad FKL) drift as sum_rkl_fkl training proceeds?
     -> per-position cos recomputed at every snapshot (same 192 positions,
        same strata, seed 0).
  B) do the actual parameter updates follow the RKL direction, the FKL
     direction, or their sum?
     -> Delta-theta between consecutive snapshots (and vs base) projected
        onto the per-stratum summed grad directions of the snapshot that
        ENDS the interval (local-end reference).

Memory design (IMPORTANT): this container has cgroup memory.high=88GiB /
memory.max=90GiB (free -g shows the host's 754 GiB and lies), and a platform
guard kills the WHOLE container when memory.current touches the high limit
(no kernel oom_kill event, exit 137, no traceback).  Peak budget here:
  3 CPU fp32 flats (base/prev/cur, 6.9 GiB each)  ~21 GiB
  1 pair of stratum summed-grad buffers (2x6.9)   ~14 GiB  (allocated ONCE
                                                   per snapshot, zero_()-
                                                   reused across strata —
                                                   the alloc/free cycle of
                                                   6.9 GiB pairs retains
                                                   ~14 GiB per boundary)
  model copies / torch runtime                    ~10 GiB
  -> ~45 GiB steady, ~56 GiB worst case.  RssAnon is logged every 25
  positions so growth is visible in the log.

Example (~100 min on the 5090 for 6 snapshots x 192 positions):
  python scripts/analysis/probe_traj_projection.py \
    --models base,step_0050,step_0100,step_0150,step_0200,orig_step_0200 \
    --out-dir outputs/traj_probe_20261204
"""

from __future__ import annotations

import argparse
import csv
import gc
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


def flat_params(params, buf):
    """CPU fp32 flat copy in student.parameters() order (preallocated buf)."""
    off = 0
    for p in params:
        n = p.numel()
        buf[off:off + n].copy_(
            p.detach().reshape(-1).to("cpu", torch.float32))
        off += n
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True,
                    help="comma-separated model dirs, ordered; first = base")
    ap.add_argument("--teacher", default=TEACHER)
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
    model_dirs = [Path(p) for p in args.models.split(",") if p.strip()]
    labels = [d.name for d in model_dirs]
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

    samples = []  # (traj_idx, pos, ids, region, mval, grp)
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
    log(f"sampling {len(samples)} positions; snapshots: {labels}")

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    pos_recs, sum_recs, proj_recs = [], [], []
    base_flat = None
    prev_flat = None
    prev_norm2 = None
    base_norm2 = None
    total = None
    offsets = None

    for si, mdir in enumerate(model_dirs):
        label = labels[si]
        log(f"=== snapshot {label} ({si + 1}/{len(model_dirs)}) ===")
        student = AutoModelForCausalLM.from_pretrained(
            mdir, torch_dtype=torch.bfloat16).cuda().eval()
        params = [p for p in student.parameters() if p.requires_grad]
        if total is None:
            total = sum(p.numel() for p in params)
            offsets = []
            off = 0
            for p_ in params:
                offsets.append((off, p_.numel()))
                off += p_.numel()
            log(f"total params: {total / 1e9:.2f}B")
        cur_flat = flat_params(params, torch.empty(total, dtype=torch.float32))
        cur_norm2 = float(torch.dot(cur_flat, cur_flat))

        # interval/base displacement norms via |a-b|^2 = |a|^2+|b|^2-2ab
        dnorm_int = dnorm_base = None
        if si > 0:
            d2 = cur_norm2 + prev_norm2 - 2 * float(torch.dot(cur_flat,
                                                              prev_flat))
            dnorm_int = max(d2, 0.0) ** 0.5
            d2b = cur_norm2 + base_norm2 - 2 * float(torch.dot(cur_flat,
                                                               base_flat))
            dnorm_base = max(d2b, 0.0) ** 0.5
            log(f"displacement norms: interval={dnorm_int:.3f} "
                f"from_base={dnorm_base:.3f}")

        # stratum buffers allocated ONCE per snapshot, zero_()-reused across
        # strata (the alloc/free cycle of 6.9 GiB pairs retains ~14 GiB per
        # boundary under this container's allocator).
        cur_key = None
        sr = torch.zeros(total, dtype=torch.float32)
        sf = torch.zeros(total, dtype=torch.float32)

        def finalize(key, sr, sf):
            agg = float((sr * sf).sum() /
                        (sr.norm() * sf.norm()).clamp_min(1e-12))
            sum_recs.append({"snapshot": label, "stratum": key,
                             "cos_aggregate_local": agg,
                             "dnorm_int": dnorm_int or 0.0,
                             "dnorm_base": dnorm_base or 0.0})
            if si == 0:
                return
            # projections of both displacements onto local-end RKL/FKL dirs;
            # dot(d, g) = g.cur - g.other avoids materializing d.
            for dtag, dnorm, other in (("interval", dnorm_int, prev_flat),
                                       ("from_base", dnorm_base, base_flat)):
                for gtag, gvec in (("rkl", sr), ("fkl", sf)):
                    dot = (float(torch.dot(gvec, cur_flat)) -
                           float(torch.dot(gvec, other)))
                    gnorm = float(gvec.norm())
                    proj_recs.append({
                        "snapshot": label, "stratum": key,
                        "dref": dtag, "ref": f"local_end_{gtag}",
                        "dot": dot,
                        "cos": dot / max(dnorm * gnorm, 1e-12),
                        "proj_over_dnorm": dot / max(dnorm, 1e-12),
                        "proj_over_refnorm": dot / max(gnorm, 1e-12),
                        "dnorm": dnorm, "refnorm": gnorm,
                    })

        for i, (t, p, ids, r, m, grp) in enumerate(samples):
            key = f"{r}|match={int(m)}|{grp}"
            if key != cur_key:
                if cur_key is not None:
                    finalize(cur_key, sr, sf)
                sr.zero_()
                sf.zero_()
                cur_key = key
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.no_grad():
                lt = teacher(input_ids=input_ids,
                             logits_to_keep=1).logits[0, -1, :]
            ls_out = student(input_ids=input_ids,
                             logits_to_keep=1).logits[0, -1, :]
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
            pos_recs.append({
                "snapshot": label, "region": r, "top1match": m,
                "trained": grp == "trained", "traj": t, "pos": p,
                "rkl": float(rkl.detach()), "fkl": float(fkl.detach()),
                "cos": cos,
                "gnorm_rkl": float(nr.sqrt()), "gnorm_fkl": float(nf.sqrt()),
            })
            student.zero_grad(set_to_none=True)
            del input_ids, lt, ls_out, lpt, lps, ps, pt, g_r, g_f
            if (i + 1) % 25 == 0:
                torch.cuda.empty_cache()
                gc.collect()
                _anon = 0
                with open("/proc/self/status") as _f:
                    for _l in _f:
                        if _l.startswith("RssAnon"):
                            _anon = int(_l.split()[1])
                log(f"  {i + 1}/{len(samples)} last cos={cos:+.3f} "
                    f"anon={_anon // 2**20}MB "
                    f"gpu={torch.cuda.memory_allocated() // 2**20}MB")
        if cur_key is not None:
            finalize(cur_key, sr, sf)
        if si == 0:
            base_flat, base_norm2 = cur_flat, cur_norm2
        prev_flat, prev_norm2 = cur_flat, cur_norm2
        del student, params, sr, sf, finalize
        gc.collect()
        torch.cuda.empty_cache()

    fields = ["snapshot", "region", "top1match", "trained", "traj", "pos",
              "rkl", "fkl", "cos", "gnorm_rkl", "gnorm_fkl"]
    with open(out / "traj_positions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pos_recs)

    by = {}
    for rec in pos_recs:
        by.setdefault((rec["snapshot"], rec["region"], rec["top1match"],
                       rec["trained"]), []).append(rec["cos"])
    agg_by = {(row["snapshot"], row["stratum"]): row["cos_aggregate_local"]
              for row in sum_recs}
    summary = []
    for (label, r, m, grp), cos_list in sorted(by.items()):
        key = f"{r}|match={int(m)}|{'trained' if grp else 'other'}"
        summary.append({
            "snapshot": label, "stratum": key, "n": len(cos_list),
            "cos_mean": float(np.mean(cos_list)),
            "cos_median": float(np.median(cos_list)),
            "frac_neg": float(np.mean([c < 0 for c in cos_list])),
            "cos_aggregate": agg_by.get((label, key)),
        })
    with open(out / "traj_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    with open(out / "traj_projections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(proj_recs[0].keys()))
        w.writeheader()
        w.writerows(proj_recs)

    (out / "summary.json").write_text(json.dumps(
        {"args": vars(args), "labels": labels,
         "n_positions": len(pos_recs)}, indent=2))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
