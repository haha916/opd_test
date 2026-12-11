#!/usr/bin/env python
"""Rescore LH-FKL on existing teacher/held-out prefixes and save top-1
probability decompositions.

For every position and every model (teacher, base student, LH-FKL arm):

  a = argmax teacher distribution
  RKL(q||t) = B(q_a; t_a) + (1-q_a) * KL(q_B || t_B)
  FKL(t||q) = B'(t_a; q_a) + (1-t_a) * KL(t_B || q_B)

where B is the binary (top token vs rest) divergence and B is over the
complement of a.  The script saves the binary and conditional terms, plus
p_S(a), p_S(s), p_T(s) before/after training.

This is the rescoring step needed for the high-KL x top-1 decomposition.
It requires a GPU; the current analysis session has none.

Example:
  python -I scripts/analysis/score_lh_fkl_top1_decomp.py \
    --teacher-glob 'scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl' \
    --heldout-data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --heldout-selected outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json \
    --base /root/autodl-tmp/models/models/Qwen3-1.7B \
    --arm outputs/bal_quad_20261128/lh_fkl/train/step_0200 \
    --out outputs/bal_quad_20261128/analysis_lh_fkl/top1_decomp.npz
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(path, device):
    from transformers import AutoModelForCausalLM

    p = Path(path).expanduser()
    if p.exists():
        path = str(p.resolve())
    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        kwargs["attn_implementation"] = "flash_attention_2"
    else:
        kwargs["device_map"] = {"": "cpu"}
        kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
    model.requires_grad_(False)
    return model


def load_teacher_rows(pattern, max_response, max_rows_per_bench=0):
    paths = sorted(Path(p) for p in glob.glob(pattern))
    rows = []
    for p in paths:
        bench = p.stem
        bench_rows = []
        for line in open(p):
            r = json.loads(line)
            r["_bench"] = r.get("bench", bench)
            r["response_ids"] = r["response_ids"][:max_response]
            if r["response_ids"]:
                bench_rows.append(r)
        if max_rows_per_bench:
            bench_rows = bench_rows[:max_rows_per_bench]
        rows.extend(bench_rows)
    return rows


def load_heldout_rows(data, selected, max_response, max_traj=0):
    all_rows = [json.loads(line) for line in open(data)]
    sel = json.load(open(selected))
    rows = [all_rows[i] for i in sel]
    if max_traj:
        rows = rows[:max_traj]
    for r in rows:
        r["response_ids"] = r["response_ids"][:max_response]
        r["_bench"] = "heldout"
    return rows


def binary_rkl(p, t, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    t = t.clamp(eps, 1 - eps)
    return p * torch.log(p / t) + (1 - p) * torch.log((1 - p) / (1 - t))


def binary_fkl(p, t, eps=1e-7):
    # KL(Bernoulli(t) || Bernoulli(p))
    p = p.clamp(eps, 1 - eps)
    t = t.clamp(eps, 1 - eps)
    return t * torch.log(t / p) + (1 - t) * torch.log((1 - t) / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-glob", required=True)
    ap.add_argument("--heldout-data", required=True)
    ap.add_argument("--heldout-selected", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--teacher-path",
                    default="/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--teacher-max-response", type=int, default=16384)
    ap.add_argument("--heldout-max-response", type=int, default=7168)
    ap.add_argument("--max-teacher-rows-per-bench", type=int, default=0)
    ap.add_argument("--max-heldout-traj", type=int, default=0)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    teacher_rows = load_teacher_rows(
        args.teacher_glob, args.teacher_max_response,
        args.max_teacher_rows_per_bench)
    heldout_rows = load_heldout_rows(
        args.heldout_data, args.heldout_selected,
        args.heldout_max_response, args.max_heldout_traj)
    log(f"teacher rows={len(teacher_rows)} heldout rows={len(heldout_rows)}")

    benches = sorted({r["_bench"] for r in teacher_rows if r["_bench"] != "heldout"})
    bench_map = {b: i for i, b in enumerate(benches)}
    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    log(f"loading base: {args.base}")
    base = load_model(args.base, args.device)
    log(f"loading arm: {args.arm}")
    arm = load_model(args.arm, args.device)
    models = {"base": base, "arm": arm}

    # output buffers
    keys = [
        "tag", "row", "pos", "bench",
        "p_t_a", "p_base_a", "p_arm_a",
        "p_base_s", "p_arm_s",
        "p_t_at_s_base", "p_t_at_s_arm",
        "top1_t", "top1_base", "top1_arm",
        "rkl_base", "rkl_arm",
        "binary_rkl_base", "binary_rkl_arm",
        "cond_rkl_base", "cond_rkl_arm",
        "fkl_base", "fkl_arm",
        "binary_fkl_base", "binary_fkl_arm",
        "cond_fkl_base", "cond_fkl_arm",
        "hs_base", "ht_base",
    ]
    buf = {k: [] for k in keys}

    def process(rows, tag):
        t0 = time.time()
        for ri, row in enumerate(rows):
            prompt = row["prompt_ids"]
            resp = row["response_ids"]
            rr = len(resp)
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long,
                                   device=args.device)
                lt = teacher(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                ls_base = base(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                ls_arm = arm(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                    lpb = torch.log_softmax(ls_base[c0:c1].float(), dim=-1)
                    lpa = torch.log_softmax(ls_arm[c0:c1].float(), dim=-1)
                    pt, pb, pa = lpt.exp(), lpb.exp(), lpa.exp()

                    t1 = pt.argmax(-1)
                    s1b = pb.argmax(-1)
                    s1a = pa.argmax(-1)
                    t1p = pt.max(-1).values
                    s1bp = pb.max(-1).values
                    s1ap = pa.max(-1).values

                    idx = t1.unsqueeze(1)
                    p_t_a = t1p
                    p_base_a = pb.gather(1, idx).squeeze(1)
                    p_arm_a = pa.gather(1, idx).squeeze(1)
                    p_base_s = s1bp
                    p_arm_s = s1ap
                    p_t_at_s_base = pt.gather(1, s1b.unsqueeze(1)).squeeze(1)
                    p_t_at_s_arm = pt.gather(1, s1a.unsqueeze(1)).squeeze(1)

                    # binary terms around teacher top-1
                    b_rkl_b = binary_rkl(p_base_a, p_t_a)
                    b_rkl_a = binary_rkl(p_arm_a, p_t_a)
                    b_fkl_b = binary_fkl(p_base_a, p_t_a)
                    b_fkl_a = binary_fkl(p_arm_a, p_t_a)

                    # conditional terms over the complement of teacher top-1
                    mask = torch.ones_like(pt)
                    mask.scatter_(1, idx, 0.0)
                    tB = pt * mask
                    tB = tB / tB.sum(-1, keepdim=True).clamp_min(1e-12)
                    lptB = torch.log(tB.clamp_min(1e-12))
                    pBb = pb * mask
                    pBb = pBb / pBb.sum(-1, keepdim=True).clamp_min(1e-12)
                    lpBb = torch.log(pBb.clamp_min(1e-12))
                    pBa = pa * mask
                    pBa = pBa / pBa.sum(-1, keepdim=True).clamp_min(1e-12)
                    lpBa = torch.log(pBa.clamp_min(1e-12))
                    c_rkl_b = (pBb * (lpBb - lptB)).sum(-1)
                    c_rkl_a = (pBa * (lpBa - lptB)).sum(-1)
                    c_fkl_b = (tB * (lptB - lpBb)).sum(-1)
                    c_fkl_a = (tB * (lptB - lpBa)).sum(-1)

                    # full-vocab totals (for sanity + weighting)
                    r_rkl_b = (pb * (lpb - lpt)).sum(-1)
                    r_rkl_a = (pa * (lpa - lpt)).sum(-1)
                    r_fkl_b = (pt * (lpt - lpb)).sum(-1)
                    r_fkl_a = (pt * (lpt - lpa)).sum(-1)

                    hs_b = -(pb * lpb).sum(-1)
                    ht_b = -(pt * lpt).sum(-1)

                    def add(k, v):
                        buf[k].append(v.detach().float().cpu().numpy())

                    add("tag", torch.full((c1 - c0,), tag, dtype=torch.int8,
                                          device=args.device))
                    add("row", torch.full((c1 - c0,), ri, dtype=torch.int32,
                                          device=args.device))
                    add("pos", torch.arange(s0 + c0, s0 + c1, dtype=torch.int32,
                                            device=args.device))
                    bid = bench_map.get(row["_bench"], -1) if tag == 0 else -1
                    add("bench", torch.full((c1 - c0,), bid,
                                            dtype=torch.int16, device=args.device))
                    add("p_t_a", p_t_a)
                    add("p_base_a", p_base_a)
                    add("p_arm_a", p_arm_a)
                    add("p_base_s", p_base_s)
                    add("p_arm_s", p_arm_s)
                    add("p_t_at_s_base", p_t_at_s_base)
                    add("p_t_at_s_arm", p_t_at_s_arm)
                    add("top1_t", t1)
                    add("top1_base", s1b)
                    add("top1_arm", s1a)
                    add("rkl_base", r_rkl_b)
                    add("rkl_arm", r_rkl_a)
                    add("binary_rkl_base", b_rkl_b)
                    add("binary_rkl_arm", b_rkl_a)
                    add("cond_rkl_base", c_rkl_b)
                    add("cond_rkl_arm", c_rkl_a)
                    add("fkl_base", r_fkl_b)
                    add("fkl_arm", r_fkl_a)
                    add("binary_fkl_base", b_fkl_b)
                    add("binary_fkl_arm", b_fkl_a)
                    add("cond_fkl_base", c_fkl_b)
                    add("cond_fkl_arm", c_fkl_a)
                    add("hs_base", hs_b)
                    add("ht_base", ht_b)

                    del (lpt, lpb, lpa, pt, pb, pa, mask, tB, lptB,
                         pBb, lpBb, pBa, lpBa)
                del lt, ls_base, ls_arm, ids
            if ri % 10 == 0:
                log(f"  tag={tag} row {ri + 1}/{len(rows)} elapsed={time.time() - t0:.0f}s")

    with torch.inference_mode():
        process(teacher_rows, 0)
        process(heldout_rows, 1)

    arrays = {k: np.concatenate(v) for k, v in buf.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    log(f"saved {out} ({len(arrays['row'])} positions)")
    del models, teacher, base, arm
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
