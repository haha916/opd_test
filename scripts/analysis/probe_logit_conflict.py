#!/usr/bin/env python
"""Function-space (logit) conflict probe: RKL vs FKL per-token forces.

For each sampled position, both KLs are scalar functions of the student's
last-position logits z (vocab-dim).  Their gradients w.r.t. z — the
"per-token forces" — have closed forms:
    gz_F[j] = p_S[j] - p_T[j]
    gz_R[j] = p_S[j]*(lr[j]+1) - p_S[j]*c,   lr=log(p_S/p_T), c=E_pS[lr+1]
(verified against autograd once at startup).

Flip condition (12-05 refinement): FKL's descent direction is set by
p_S-p_T; RKL's by lr+1-c.  Flips concentrate on "mildly student-favored"
tokens (lr+1<c) and only exist while the student is soft (large c).

2026-12-05 additions (full-rerun spec, TASKS.md):
  1. --spec position presets with the DESIGN quadrant definition
     (hs/ht thresholds AND rkl1>0.2 floor, matching
     make_balanced_quadrant_masks.py:144-147) so trained/other comparisons
     are same-caliber; legacy16 reproduces the 12-04 run exactly.
  2. per_token.csv: every conflicted token with pS/pT/gzR/gzF/minforce.
  3. magnitude-aware conflict masses:
       mass_w  = sum pS * minforce/force_top          (force-weighted)
       mass_t  = sum pS over flips with minforce > 1% * force_top
     reported next to the original mass.
  4. summary.csv with four estimators per metric: t10 (trim 10% each
     side), median, mean + heavy-position shares; sorted by mass t10.
  5. tokens_by_stratum.csv: per-stratum top conflict tokens.
  6. batched left-padded forwards (sorted by length, auto-halve on OOM);
     measured serial rate was ~44 s/position, full LH = 3,031 positions.

Use --check-spec to print resolved stratum counts without a GPU;
--dry-run to sample positions and print length stats.

Runtime: batched forward dominates; grad w.r.t. z only (no network
backprop) except --param-cos compute (adds a student backward per
position not found in the join CSV).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
STUDENT = "/root/autodl-tmp/models/models/Qwen3-1.7B"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"
POS_NPZ = REPO / "tasks/sum_rkl_fkl_20261203/positions_mixed.npz"
FEAT_NPZ = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"
PARAM_COS_CSV = REPO / "outputs/grad_cos_probe_20261204/grad_cos_positions.csv"
REGIONS = ["HH", "HL", "LH", "LL"]
TOPK_CONFLICT = 64
MASS_W_FLOOR = 0.01  # minforce threshold fraction of force_top for mass_t
OOM_ERR = getattr(torch, "OutOfMemoryError", None) or \
    torch.cuda.OutOfMemoryError

# spec -> (regions, use_kl_floor, default_n_per_stratum or None for ALL)
SPECS = {
    "legacy16":  (["HH", "HL", "LH", "LL"], False, 16),
    "p0_lh":     (["LH"], True, None),
    "p1_ll":     (["LL"], True, 500),
    "p1_hh":     (["HH"], True, 500),
    "p2_hh_all": (["HH"], True, None),
    "p2_ll_all": (["LL"], True, None),
    "p2_hl":     (["HL"], True, None),
    # flag-defined regions (all flagged positions; flags must exist in
    # --positions-npz): conflict-creation probe, 2026-12-06
    "zcflags":   (["zc760", "hi760", "lo760", "ll500"], False, None),
}


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def t10(v):
    """Trim 10% from each end (ceil), mean of the middle; NaN if n<10."""
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    if n < 10:
        return float("nan")
    k = math.ceil(n * 0.1)
    return float(v[k:n - k].mean())


def resolve_strata(pz, feat, spec_name, n_per_stratum, seed):
    """Return (samples, stratum_counts).

    samples: list of (traj, pos, region, match, grp) before length guards.
    Quadrant defs follow the DESIGN convention when the spec uses the KL
    floor: (hs>1 / ht>1) & (rkl1>0.2); legacy16 uses bare hs/ht like the
    12-04 run.
    """
    regions, use_floor, spec_default_n = SPECS[spec_name]
    n = spec_default_n if n_per_stratum is None else n_per_stratum
    rng = random.Random(seed)

    if spec_name == "zcflags":
        match_all = feat["top1match_base"].astype(bool)
        samples, counts = [], {}
        for flag in regions:
            idx = np.flatnonzero(pz[flag].astype(bool))
            counts[f"{flag}|ALL"] = int(len(idx))
            for i in idx:
                samples.append((int(pz["traj"][i]), int(pz["pos"][i]),
                                flag, bool(match_all[i]), "other"))
        return samples, counts

    hs, ht = pz["hs"].astype(float), pz["ht"].astype(float)
    r1 = pz["rkl1"].astype(float)
    match = feat["top1match_base"].astype(bool)
    trained = pz["mix_common_760"].astype(bool)
    sh, th = hs > 1.0, ht > 1.0
    floor = r1 > 0.2 if use_floor else np.ones_like(r1, dtype=bool)
    quads = {
        "HH": sh & th & floor, "HL": sh & ~th & floor,
        "LH": ~sh & th & floor, "LL": ~sh & ~th & floor,
    }

    samples, counts = [], {}
    for r in regions:
        for m in (True, False):
            base = quads[r] & (match == m)
            for grp, gmask in (("trained", base & trained),
                               ("other", base & ~trained)):
                idx = np.flatnonzero(gmask)
                counts[f"{r}|match={int(m)}|{grp}"] = int(len(idx))
                if len(idx) == 0:
                    continue
                if n is None:                      # ALL
                    take = range(len(idx))
                else:
                    take = rng.sample(range(len(idx)),
                                      min(n, len(idx)))
                for i in take:
                    samples.append((int(pz["traj"][idx[i]]),
                                    int(pz["pos"][idx[i]]),
                                    r, bool(m), grp))
    return samples, counts


def build_batches(samples, rows, max_tokens):
    """Length-guarded sample list sorted by token length for batching."""
    keep = []
    for (t, p, r, m, grp) in samples:
        n_resp = min(len(rows[t]["response_ids"]), 7168)
        if p >= n_resp:
            continue
        ids = rows[t]["prompt_ids"] + rows[t]["response_ids"][:p]
        if len(ids) + 1 > max_tokens:
            continue
        keep.append((t, p, r, m, grp, ids))
    keep.sort(key=lambda s: len(s[5]))
    return keep


def pad_batch(chunk, pad_id):
    lens = [len(s[5]) for s in chunk]
    maxlen = max(lens)
    B = len(chunk)
    ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((B, maxlen), dtype=torch.long)
    for i, s in enumerate(chunk):
        L = lens[i]
        ids[i, maxlen - L:] = torch.tensor(s[5], dtype=torch.long)
        attn[i, maxlen - L:] = 1
    pos = (attn.cumsum(1) - 1).clamp_min(0)
    return ids, attn, pos


def last_logits(model, ids, attn, pos):
    out = model(input_ids=ids, attention_mask=attn, position_ids=pos,
                logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].float()


def run_chunk(model, chunk, pad_id, bs):
    """Yield (index-in-chunk, last-position logits (V,)) with OOM halving."""
    i0 = 0
    while i0 < len(chunk):
        sub = chunk[i0:i0 + bs]
        try:
            ids, attn, pos = pad_batch(sub, pad_id)
            out = last_logits(model, ids.cuda(), attn.cuda(), pos.cuda())
        except OOM_ERR:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"  OOM -> batch_size={bs}")
            continue
        for j in range(len(sub)):
            yield i0 + j, out[j]
        i0 += len(sub)


def param_cosine(student, ids, lpt):
    """Parameter-space cos via full backward (used when not in join CSV).

    12-05 fix: accumulate dot/norms pairwise over params instead of
    materializing two 1.7B-element vectors, and fall back to "" on OOM
    (long sequences near the end of the length-sorted queue blew 32GB).
    """
    try:
        z = student(input_ids=torch.tensor([ids]).cuda(), logits_to_keep=1,
                    use_cache=False).logits[0, -1, :].float()
        ps = F.log_softmax(z, dim=-1).exp()
        lps = F.log_softmax(z, dim=-1)
        rkl = (ps * (lps - lpt)).sum()
        fkl = (lpt.exp() * (lpt - lps)).sum()
        params = [p for p in student.parameters() if p.requires_grad]
        gR = torch.autograd.grad(rkl, params, allow_unused=True,
                                 retain_graph=True)
        gF = torch.autograd.grad(fkl, params, allow_unused=True)
        dot = nR = nF = 0.0
        for g_r, g_f in zip(gR, gF):
            if g_r is None or g_f is None:
                continue
            a = g_r.detach().reshape(-1).float()
            b = g_f.detach().reshape(-1).float()
            dot += float(a.dot(b))
            nR += float(a.pow(2).sum())
            nF += float(b.pow(2).sum())
        return dot / math.sqrt(max(nR * nF, 1e-30))
    except OOM_ERR:
        torch.cuda.empty_cache()
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=STUDENT)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--positions-npz", default=str(POS_NPZ))
    ap.add_argument("--features-npz", default=str(FEAT_NPZ))
    ap.add_argument("--param-cos-csv", default=str(PARAM_COS_CSV))
    ap.add_argument("--spec", default="legacy16", choices=sorted(SPECS))
    ap.add_argument("--n-per-stratum", type=int, default=None,
                    help="override the spec's sampling size; "
                         "None = spec default (16 legacy, 500 p1, ALL p0/p2)")
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--param-cos", default="auto",
                    choices=["auto", "join", "compute", "none"],
                    help="auto: join CSV when (traj,pos) present, else compute")
    ap.add_argument("--topk-tokens", type=int, default=8)
    ap.add_argument("--check-spec", action="store_true",
                    help="print resolved stratum counts and exit (no GPU)")
    ap.add_argument("--dry-run", action="store_true",
                    help="sample positions, print length stats and exit")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    pz = load_npz(args.positions_npz)
    feat = load_npz(args.features_npz)
    assert np.array_equal(pz["traj"], feat["traj"]) and \
        np.array_equal(pz["pos"], feat["pos"])

    samples, counts = resolve_strata(pz, feat, args.spec,
                                     args.n_per_stratum, args.seed)
    log(f"spec={args.spec} sampled {len(samples)} positions")
    for k, v in sorted(counts.items()):
        log(f"  pool {k}: {v}")

    keep = build_batches(samples, rows, args.max_tokens)
    lens = [len(s[5]) for s in keep]
    log(f"after length guard: {len(keep)} positions, "
        f"len p10/median/p90 = "
        f"{np.quantile(lens, [.1, .5, .9]).round(0) if lens else '[]'}")

    if args.check_spec:
        log("check-spec exit (no models loaded)")
        return
    if args.dry_run:
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    param_cos = {}
    if os.path.exists(args.param_cos_csv) and args.param_cos != "compute":
        for r in csv.DictReader(open(args.param_cos_csv)):
            param_cos[(int(r["traj"]), int(r["pos"]))] = float(r["cos"])

    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16).cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.student)
    pad_id = tok.pad_token_id or tok.eos_token_id

    recs, token_rows, tok_conflict = {}, [], \
        defaultdict(lambda: [0, 0.0, 0.0, 0.0])   # id->[n, pS, pT, minforce]

    def process_chunk(chunk):
        n_done = len(recs)
        with torch.inference_mode():
            lts = {ci: t.clone() for ci, t in
                   run_chunk(teacher, chunk, pad_id, args.batch_size)}
            lzs = {ci: z.clone() for ci, z in
                   run_chunk(student, chunk, pad_id, args.batch_size)}
        for ci, (t, p, r, m, grp, ids) in enumerate(chunk):
            lpt = F.log_softmax(lts[ci], dim=-1)
            pt = lpt.exp()
            z = lzs[ci].clone()
            z.requires_grad_(True)
            lps = F.log_softmax(z, dim=-1)
            ps = lps.exp()
            rkl = (ps * (lps - lpt)).sum()
            fkl = (pt * (lpt - lps)).sum()
            gz_R = torch.autograd.grad(rkl, z, retain_graph=True)[0]
            gz_F = torch.autograd.grad(fkl, z)[0]

            lr = lps - lpt
            c = float((ps * (lr + 1)).sum())
            aF = ps - pt
            aR = ps * (lr + 1) - ps * c
            if n_done == 0 and ci == 0:
                log(f"closed-form check: max|aF-gzF|="
                    f"{float((aF - gz_F).abs().max()):.2e} "
                    f"max|aR-gzR|={float((aR - gz_R).abs().max()):.2e}")

            cos_fn = float((gz_R * gz_F).sum() /
                           (gz_R.norm() * gz_F.norm()).clamp_min(1e-30))

            force = gz_R.abs() + gz_F.abs()
            k = min(TOPK_CONFLICT, force.numel())
            top = torch.topk(force, k).indices
            conf = top[(gz_R[top] * gz_F[top]) < 0]
            conflict_mass = float(ps[conf].sum())
            minforce = torch.minimum(gz_R[conf].abs(), gz_F[conf].abs())
            force_top = float(force[top].max())
            w = minforce / max(force_top, 1e-30)
            mass_w = float((ps[conf] * w).sum())
            big = minforce > (MASS_W_FLOOR * force_top)
            mass_t = float(ps[conf][big].sum())

            # parameter-space cos
            if args.param_cos == "join":
                cp = param_cos.get((t, p), "")
            elif args.param_cos == "none":
                cp = ""
            else:  # auto / compute
                cp = param_cos.get((t, p))
                if cp is None and args.param_cos in ("auto", "compute"):
                    cp = param_cosine(student, ids, lpt)
                elif cp is None:
                    cp = ""

            recs[(t, p, r, m, grp)] = {
                "region": r, "top1match": m, "trained": grp == "trained",
                "traj": t, "pos": p,
                "rkl": float(rkl.detach()), "fkl": float(fkl.detach()),
                "cos_fn": cos_fn, "cos_param": cp,
                "conflict_mass_ps": conflict_mass,
                "conflict_mass_w": mass_w, "conflict_mass_t01": mass_t,
                "n_conflict": int(conf.numel()),
                "n_conflict_t01": int(big.sum()),
                "force_top": force_top, "c_baseline": c,
            }

            conf_l = conf.tolist()
            order = torch.argsort(minforce, descending=True).tolist()
            for rank, j in enumerate(order):
                jid = conf_l[j]
                piece = tok.convert_ids_to_tokens([jid])[0]
                mf = float(minforce[j])
                token_rows.append({
                    "region": r, "top1match": m, "trained": grp == "trained",
                    "traj": t, "pos": p, "token_id": jid, "piece": repr(piece),
                    "pS": float(ps[jid]), "pT": float(pt[jid]),
                    "gzR": float(gz_R[jid]), "gzF": float(gz_F[jid]),
                    "minforce": mf,
                })
                if rank < args.topk_tokens:
                    tc = tok_conflict[jid]
                    tc[0] += 1
                    tc[1] += float(ps[jid])
                    tc[2] += float(pt[jid])
                    tc[3] += mf
            if (len(recs) % 25) == 0:
                log(f"  {len(recs)}/{len(keep)} last cos_fn={cos_fn:+.3f} "
                    f"mass={conflict_mass:.4f} mass_w={mass_w:.4f} "
                    f"anon={_anon_mb():.0f}MB gpu={_gpu_mb():.0f}MB")

    # sort keys are (length-ordered) chunk boundaries; process sequentially
    chunk_cur = []
    for s in keep:
        chunk_cur.append(s)
        if len(chunk_cur) >= args.batch_size * 4:
            process_chunk(chunk_cur)
            chunk_cur = []
            torch.cuda.empty_cache()   # fight fragmentation from long-seq backwards
    if chunk_cur:
        process_chunk(chunk_cur)
        torch.cuda.empty_cache()

    ordered = [recs[(t, p, r, m, g)] for (t, p, r, m, g, _) in keep]
    fields = list(ordered[0].keys())
    with open(out / "positions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(ordered)

    with open(out / "per_token.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(token_rows[0].keys()))
        w.writeheader()
        w.writerows(token_rows)

    # stratum summary: four estimators per metric, sorted by mass t10
    by = defaultdict(list)
    for row in ordered:
        by[(row["region"], row["top1match"], row["trained"])].append(row)
    summary = []
    for (r, m, grp), lst in sorted(by.items()):
        key = f"{r}|match={int(m)}|{'trained' if grp else 'other'}"
        row = {"stratum": key, "n": len(lst)}
        for metric in ("cos_fn", "cos_param", "conflict_mass_ps",
                       "conflict_mass_w", "conflict_mass_t01",
                       "n_conflict", "n_conflict_t01"):
            nums = [x[metric] for x in lst if x[metric] != ""]
            row[metric + "_t10"] = t10(nums) if len(nums) >= 10 else None
            row[metric + "_median"] = (float(np.median(nums))
                                       if nums else None)
            row[metric + "_mean"] = (float(np.mean(nums)) if nums else None)
        row["pct_mass_gt50"] = 100 * np.mean(
            [x["conflict_mass_ps"] > 0.5 for x in lst])
        row["pct_mass_gt10"] = 100 * np.mean(
            [x["conflict_mass_ps"] > 0.1 for x in lst])
        summary.append(row)
    summary.sort(key=lambda x: (x["conflict_mass_ps_t10"]
                                if x["conflict_mass_ps_t10"] is not None
                                else -1), reverse=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # global + per-stratum token tables
    def write_tokens(fname, items):
        pieces = tok.convert_ids_to_tokens([i for i, _ in items])
        with open(out / fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["token_id", "piece", "n_positions", "total_pS",
                        "total_pT", "total_minforce"])
            for (jid, (n, ps_, pt_, mf)), piece in zip(items, pieces):
                w.writerow([jid, repr(piece), n, f"{ps_:.5f}",
                            f"{pt_:.5f}", f"{mf:.3e}"])

    write_tokens("tokens.csv",
                 sorted(tok_conflict.items(),
                        key=lambda kv: kv[1][3], reverse=True)[:50])
    bys = defaultdict(dict)
    for row in token_rows:
        key = (f"{row['region']}|match={int(row['top1match'])}|"
               f"{'trained' if row['trained'] else 'other'}")
        d = bys[key].setdefault(row["token_id"], [0, 0.0, 0.0, 0.0])
        d[0] += 1
        d[1] += row["pS"]
        d[2] += row["pT"]
        d[3] += row["minforce"]
    with open(out / "tokens_by_stratum.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "token_id", "piece", "n_positions",
                    "total_pS", "total_pT", "total_minforce"])
        for key, d in sorted(bys.items()):
            items = sorted(d.items(), key=lambda kv: kv[1][3],
                           reverse=True)[:20]
            for jid, (n, ps_, pt_, mf) in items:
                piece = tok.convert_ids_to_tokens([jid])[0]
                w.writerow([key, jid, repr(piece), n, f"{ps_:.5f}",
                            f"{pt_:.5f}", f"{mf:.3e}"])

    (out / "summary.json").write_text(json.dumps(
        {"args": vars(args), "stratum_pool_counts": counts,
         "n_positions": len(ordered)}, indent=2))
    log(f"wrote {out}")


def _anon_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1


def _gpu_mb():
    try:
        return torch.cuda.memory_allocated() / 2**20
    except Exception:
        return -1


if __name__ == "__main__":
    main()
