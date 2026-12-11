#!/usr/bin/env python
"""Alternating FKL then RKL on the fixed 64-trajectory pool.

Each outer step:
  1) FKL sub-step: no-grad pass computes positions where any teacher token
     p_T>5% has student p_S<5%; grad pass applies full-vocab FKL only at
     those positions, normalized by the selected count; optimizer step.
  2) RKL sub-step: full-vocab RKL at *all* positions, normalized by the
     all-position count; optimizer step.

This is 200 outer steps = 400 optimizer updates (two updates per outer step).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO_ROOT / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"
BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(path, trainable):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    if trainable:
        m.train()
        m.gradient_checkpointing_enable()
    else:
        m.eval()
        m.requires_grad_(False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-path", default=BASE)
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=200,
                    help="outer steps; each does one FKL update then one RKL update")
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher-threshold", type=float, default=0.05)
    ap.add_argument("--student-threshold", type=float, default=0.05)
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    config = {
        "data": str(args.data), "selected": str(args.selected),
        "mode": "alternating_fkl_rkl",
        "teacher_threshold": args.teacher_threshold,
        "student_threshold": args.student_threshold,
        "steps": args.steps, "optimizer_updates": args.steps * 2,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "grad_clip": args.grad_clip,
        "seed": args.seed, "model_path": args.model_path,
        "teacher_path": args.teacher_path, "max_response": args.max_response,
        "chunk": args.chunk, "segment": args.segment,
        "loss": ("per outer step: (1) full-vocab FKL only at positions where "
                 f"any teacher token p_T>{args.teacher_threshold} has "
                 f"p_S<{args.student_threshold}, normalized by selected count; "
                 "then (2) full-vocab RKL at all positions, normalized by all "
                 "positions; each sub-step has its own optimizer update"),
        "weights_saved": bool(args.save_final),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    log("loading teacher")
    teacher = load_model(args.teacher_path, trainable=False)
    log("loading student")
    student = load_model(args.model_path, trainable=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    ptr = 0
    t0 = time.time()
    metrics_path = out_dir / "metrics.jsonl"

    with open(metrics_path, "w") as fm:
        for step in range(1, args.steps + 1):
            batch = []
            while len(batch) < args.batch_size:
                if ptr >= len(order):
                    rng.shuffle(order); ptr = 0
                batch.append(order[ptr]); ptr += 1
            total_all = sum(len(rows[i]["response_ids"]) for i in batch)

            # ---------------- FKL sub-step ----------------
            masks = {}
            total_fkl = 0
            student.eval()
            student.gradient_checkpointing_disable()
            with torch.no_grad():
                for pi in batch:
                    r = rows[pi]
                    rr = len(r["response_ids"])
                    m = np.zeros(rr, dtype=bool)
                    for s0 in range(0, rr, args.segment):
                        s1 = min(rr, s0 + args.segment)
                        L = s1 - s0
                        ids = torch.tensor(
                            [r["prompt_ids"] + r["response_ids"][:s1]],
                            dtype=torch.long, device="cuda")
                        lt = teacher(
                            input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                        ls = student(
                            input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                        for c0 in range(0, L, args.chunk):
                            c1 = min(L, c0 + args.chunk)
                            lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                            lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                            pt = lpt.exp()
                            ps = lps.exp()
                            unc = ((pt > args.teacher_threshold) &
                                   (ps < args.student_threshold)).any(-1)
                            m[s0 + c0:s0 + c1] = unc.cpu().numpy()
                            del lpt, lps, pt, ps, unc
                        del ids, lt, ls
                    masks[pi] = m
                    total_fkl += int(m.sum())
            student.train()
            student.gradient_checkpointing_enable()

            opt.zero_grad()
            fkl_sum_total = 0.0
            if total_fkl > 0:
                for pi in batch:
                    r = rows[pi]
                    rr = len(r["response_ids"])
                    mask = masks[pi]
                    for s0 in range(0, rr, args.segment):
                        s1 = min(rr, s0 + args.segment)
                        L = s1 - s0
                        ids = torch.tensor(
                            [r["prompt_ids"] + r["response_ids"][:s1]],
                            dtype=torch.long, device="cuda")
                        with torch.no_grad():
                            lt = teacher(
                                input_ids=ids,
                                logits_to_keep=L + 1).logits[0, :L, :]
                        ls = student(
                            input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                        seg_sum = torch.zeros((), device="cuda")
                        for c0 in range(0, L, args.chunk):
                            c1 = min(L, c0 + args.chunk)
                            lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                            lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                            pt = lpt.exp()
                            fkl_pos = (pt * (lpt - lps)).sum(-1)
                            m = torch.tensor(
                                mask[s0 + c0:s0 + c1], dtype=torch.bool,
                                device="cuda")
                            if m.any():
                                seg_sum = seg_sum + fkl_pos[m].sum()
                            del lpt, lps, pt, fkl_pos, m
                        if mask[s0:s1].any():
                            (seg_sum / total_fkl).backward()
                            fkl_sum_total += float(seg_sum.detach())
                        del ids, lt, ls
                torch.nn.utils.clip_grad_norm_(
                    student.parameters(), args.grad_clip)
                opt.step()
            opt.zero_grad()

            # ---------------- RKL sub-step ----------------
            rkl_sum_total = 0.0
            for pi in batch:
                r = rows[pi]
                rr = len(r["response_ids"])
                for s0 in range(0, rr, args.segment):
                    s1 = min(rr, s0 + args.segment)
                    L = s1 - s0
                    ids = torch.tensor(
                        [r["prompt_ids"] + r["response_ids"][:s1]],
                        dtype=torch.long, device="cuda")
                    with torch.no_grad():
                        lt = teacher(
                            input_ids=ids,
                            logits_to_keep=L + 1).logits[0, :L, :]
                    ls = student(
                        input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                    seg_sum = torch.zeros((), device="cuda")
                    for c0 in range(0, L, args.chunk):
                        c1 = min(L, c0 + args.chunk)
                        lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                        lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                        ps = lps.exp()
                        rkl_pos = (ps * (lps - lpt)).sum(-1)
                        seg_sum = seg_sum + rkl_pos.sum()
                        del lpt, lps, ps, rkl_pos
                    (seg_sum / total_all).backward()
                    rkl_sum_total += float(seg_sum.detach())
                    del ids, lt, ls
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            opt.step()

            rec = {
                "step": step,
                "n_positions_all": int(total_all),
                "n_fkl_selected": int(total_fkl),
                "fkl_frac": total_fkl / max(total_all, 1),
                "mean_fkl_selected": fkl_sum_total / max(total_fkl, 1),
                "mean_rkl_all": rkl_sum_total / max(total_all, 1),
                "elapsed_s": float(time.time() - t0),
            }
            fm.write(json.dumps(rec) + "\n"); fm.flush()
            if step % 5 == 0 or step == 1:
                log(f"step {step}/{args.steps} fkl={total_fkl}/{total_all} "
                    f"({100*total_fkl/max(total_all,1):.1f}%) "
                    f"fkl_loss={rec['mean_fkl_selected']:.5f} "
                    f"rkl_all={rec['mean_rkl_all']:.5f} "
                    f"elapsed={rec['elapsed_s']:.0f}s")
            del masks

    if args.save_final:
        ckpt = out_dir / f"step_{args.steps:04d}"
        log(f"saving checkpoint to {ckpt}")
        student.save_pretrained(ckpt, safe_serialization=True)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model_path).save_pretrained(ckpt)
    final = {"final_step": args.steps, "lr": args.lr,
             "optimizer_updates": args.steps * 2,
             "fkl_frac_last": total_fkl / max(total_all, 1),
             "save_final": bool(args.save_final)}
    with open(out_dir / "final.json", "w") as f:
        json.dump(final, f, indent=2)
    log(f"final: {json.dumps(final)}")
    del student, teacher
    gc.collect(); torch.cuda.empty_cache()
    log(f"done; out={out_dir}")


if __name__ == "__main__":
    main()
