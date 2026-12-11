#!/usr/bin/env python
"""Fixed-pool RKL training with TIP Soft-OR dynamic selection.

TIP (Token Importance in On-Policy Distillation) scores each position by a
Soft-OR of normalized student entropy and normalized teacher-student
divergence (reverse KL):

    h_t     = H(p_S(·|c_t))                    (student entropy, nats)
    delta_t = KL(p_S(·|c_t) || p_T(·|c_t))     (per-token reverse KL)
    h_hat   = minmax(clip(h_t, q98_batch))
    d_hat   = minmax(delta_t)
    s_t     = h_hat + d_hat - h_hat * d_hat

Select the top ``--top-frac`` positions by s_t (TIP paper uses 20% for
Soft-OR), then train RKL only there.  The mask is recomputed every step.

Two passes as in the other dynamic-mask trainers: no-grad score/select, then
grad RKL on the selected positions.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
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


def entropy(lp):
    p = lp.exp()
    return -(p * lp).sum(-1)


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
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-frac", type=float, default=0.20,
                    help="select this fraction of positions by TIP Soft-OR")
    ap.add_argument("--ent-clip-quantile", type=float, default=0.98,
                    help="clip student entropy at this batch quantile before "
                         "min-max normalization")
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    ap.add_argument("--save-every", type=int, default=0,
                    help="save a checkpoint every N steps (0 = only final)")
    ap.add_argument("--keep-last-only", action="store_true", default=False,
                    help="delete the previous checkpoint after saving a new one")
    ap.add_argument("--stop-selected-frac", type=float, default=0.0,
                    help="stop once selected positions / all positions < this "
                         "fraction (0 = never stop early)")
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
        "mode": "dynamic_tip",
        "top_frac": args.top_frac,
        "ent_clip_quantile": args.ent_clip_quantile,
        "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment,
        "loss": (f"RKL at top {args.top_frac:.0%} positions by TIP Soft-OR "
                  f"= h_hat + d_hat - h_hat*d_hat "
                  f"(entropy clip q={args.ent_clip_quantile}), "
                  "recomputed each step"),
        "weights_saved": bool(args.save_final) or args.save_every > 0,
        "save_every": args.save_every,
        "keep_last_only": args.keep_last_only,
        "stop_selected_frac": args.stop_selected_frac,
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
    last_ckpt = None

    def save_checkpoint(student, step):
        ckpt = out_dir / f"step_{step:04d}"
        log(f"saving checkpoint to {ckpt}")
        student.save_pretrained(ckpt, safe_serialization=True)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model_path).save_pretrained(ckpt)
        (out_dir / "latest_checkpoint.txt").write_text(str(ckpt) + "\n")
        if (args.keep_last_only and last_ckpt is not None
                and Path(last_ckpt) != ckpt):
            log(f"removing previous checkpoint {last_ckpt}")
            shutil.rmtree(last_ckpt, ignore_errors=True)
        return ckpt

    with open(metrics_path, "w") as fm:
        for step in range(1, args.steps + 1):
            batch = []
            while len(batch) < args.batch_size:
                if ptr >= len(order):
                    rng.shuffle(order); ptr = 0
                batch.append(order[ptr]); ptr += 1

            # ---- pass 1: dynamic TIP Soft-OR top-fraction mask ----
            h_by_pi = {}
            d_by_pi = {}
            total_all = 0
            student.eval()
            student.gradient_checkpointing_disable()
            with torch.no_grad():
                for pi in batch:
                    r = rows[pi]
                    rr = len(r["response_ids"])
                    h_arr = np.empty(rr, dtype=np.float32)
                    d_arr = np.empty(rr, dtype=np.float32)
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
                            ps = lps.exp()
                            hs = -(ps * lps).sum(-1)
                            delta = (ps * (lps - lpt)).sum(-1)
                            h_arr[s0 + c0:s0 + c1] = hs.cpu().numpy()
                            d_arr[s0 + c0:s0 + c1] = delta.cpu().numpy()
                            del lpt, lps, ps, hs, delta
                        del ids, lt, ls
                    h_by_pi[pi] = h_arr
                    d_by_pi[pi] = d_arr
                    total_all += rr
            n_keep = max(1, int(round(args.top_frac * total_all)))
            all_h = np.concatenate([h_by_pi[pi] for pi in batch])
            all_d = np.concatenate([d_by_pi[pi] for pi in batch])
            q = np.quantile(all_h, args.ent_clip_quantile)
            all_h = np.minimum(all_h, q)
            def mm(x):
                return (x - x.min()) / (x.max() - x.min() + 1e-9)
            h_hat = mm(all_h)
            d_hat = mm(all_d)
            score = h_hat + d_hat - h_hat * d_hat
            keep = np.zeros(len(score), dtype=bool)
            keep[np.argsort(-score)[:n_keep]] = True
            masks = {}
            start = 0
            for pi in batch:
                rr = len(h_by_pi[pi])
                masks[pi] = keep[start:start + rr]
                start += rr
            total_sel = int(keep.sum())
            student.train()
            student.gradient_checkpointing_enable()

            # ---- pass 2: grad pass with fixed mask ----
            opt.zero_grad()
            train_sum = 0.0
            rkl_all_sum = fkl_all_sum = 0.0
            rkl_sel_sum = fkl_sel_sum = 0.0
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
                            input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                    ls = student(
                        input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                    loss_sum = ls.new_zeros(())
                    for c0 in range(0, L, args.chunk):
                        c1 = min(L, c0 + args.chunk)
                        lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                        lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                        ps = lps.exp()
                        pt = lpt.exp()
                        rkl_pos = (ps * (lps - lpt)).sum(-1)
                        with torch.no_grad():
                            fkl_pos = (pt * (lpt - lps.detach())).sum(-1)
                        m = torch.tensor(
                            mask[s0 + c0:s0 + c1], dtype=torch.bool,
                            device="cuda")
                        if m.any():
                            loss_sum = loss_sum + rkl_pos[m].sum()
                            rkl_sel_sum += float(rkl_pos.detach()[m].sum())
                            fkl_sel_sum += float(fkl_pos[m].sum())
                        rkl_all_sum += float(rkl_pos.detach().sum())
                        fkl_all_sum += float(fkl_pos.sum())
                        del lpt, lps, ps, pt, rkl_pos, fkl_pos
                    if mask[s0:s1].any():
                        (loss_sum / total_sel).backward()
                    train_sum += float(loss_sum.detach())
                    del ids, lt, ls, loss_sum
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            opt.step()

            rec = {
                "step": step, "mode": "dynamic_tip",
                "top_frac": args.top_frac,
                "ent_clip_quantile": args.ent_clip_quantile,
                "n_positions_all": int(total_all),
                "n_positions_selected": int(total_sel),
                "selected_frac": total_sel / max(total_all, 1),
                "mean_rkl_selected": train_sum / max(total_sel, 1),
                "mean_rkl_all": rkl_all_sum / max(total_all, 1),
                "mean_fkl_selected": fkl_sel_sum / max(total_sel, 1),
                "mean_fkl_all": fkl_all_sum / max(total_all, 1),
                "elapsed_s": float(time.time() - t0),
            }
            stop_now = (
                args.stop_selected_frac > 0
                and rec["selected_frac"] < args.stop_selected_frac
            )
            save_now = (
                (args.save_every > 0 and step % args.save_every == 0)
                or stop_now
                or (step == args.steps and args.save_final)
            )
            ckpt = None
            if save_now:
                ckpt = save_checkpoint(student, step)
                last_ckpt = ckpt
            rec["checkpoint"] = str(ckpt) if ckpt else None
            rec["stop_now"] = bool(stop_now)
            fm.write(json.dumps(rec) + "\n"); fm.flush()
            if step % 5 == 0 or step == 1 or stop_now or save_now:
                log(f"step {step}/{args.steps} sel={total_sel}/{total_all} "
                    f"({100*total_sel/total_all:.1f}%) "
                    f"rkl_sel={rec['mean_rkl_selected']:.5f} "
                    f"rkl_all={rec['mean_rkl_all']:.5f} "
                    f"elapsed={rec['elapsed_s']:.0f}s")
            if stop_now:
                log(f"stop: selected_frac {rec['selected_frac']:.4f} < "
                    f"{args.stop_selected_frac}")
                break
            del masks

    if last_ckpt is None and args.save_final:
        last_ckpt = save_checkpoint(student, step)
    final = {
        "final_step": int(step),
        "final_checkpoint": str(last_ckpt) if last_ckpt else None,
        "stop_selected_frac": args.stop_selected_frac,
        "last_selected_count": int(rec["n_positions_selected"]),
        "last_selected_frac": float(rec["selected_frac"]),
        "stopped_early": bool(rec.get("stop_now", False)),
        "lr": args.lr,
        "save_every": args.save_every,
        "keep_last_only": args.keep_last_only,
    }
    with open(out_dir / "final.json", "w") as f:
        json.dump(final, f, indent=2)
    log(f"final: {json.dumps(final)}")
    del student, teacher
    gc.collect(); torch.cuda.empty_cache()
    log(f"done; out={out_dir}")


if __name__ == "__main__":
    main()
