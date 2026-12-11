#!/usr/bin/env python
"""Fixed-pool RKL training with TA-OPD teachability selection.

TA-OPD (arXiv 2605.26844) computes, at each position:
  S = student top-K support, T = teacher top-K support, U = S union T
  D = KL(renormalized p_T on U || renormalized p_S on U)   (disagreement)
  C = sum_{v in S} p_T(v)                                  (compatibility)
  s = Norm(D) * Norm(C)                                    (teachability)

Norm is per-batch 5-95% clipping to [0,1].  Select the top ``--top-frac``
positions by s (paper uses 5% for the main TA-OPD budget), then train RKL only
there.  The mask is recomputed every step.

Two passes as in the other dynamic-mask trainers.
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
    ap.add_argument("--top-frac", type=float, default=0.05,
                    help="select this fraction of positions by teachability")
    ap.add_argument("--topk", type=int, default=16,
                    help="K for student/teacher top-K supports")
    ap.add_argument("--norm-low", type=float, default=0.05,
                    help="lower quantile for batch robust normalization")
    ap.add_argument("--norm-high", type=float, default=0.95,
                    help="upper quantile for batch robust normalization")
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
        "mode": "dynamic_taopd",
        "top_frac": args.top_frac,
        "topk": args.topk,
        "norm_low": args.norm_low,
        "norm_high": args.norm_high,
        "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment,
        "loss": (f"RKL at top {args.top_frac:.0%} positions by TA-OPD "
                  f"teachability = Norm(D) * Norm(C), K={args.topk}, "
                  f"norm q=[{args.norm_low},{args.norm_high}] "
                  "(recomputed each step)"),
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

            # ---- pass 1: TA-OPD teachability top-fraction mask ----
            d_by_pi = {}
            c_by_pi = {}
            total_all = 0
            student.eval()
            student.gradient_checkpointing_disable()
            with torch.no_grad():
                for pi in batch:
                    r = rows[pi]
                    rr = len(r["response_ids"])
                    d_arr = np.empty(rr, dtype=np.float32)
                    c_arr = np.empty(rr, dtype=np.float32)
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
                            pt = lpt.exp()
                            topS = lps.topk(args.topk, dim=-1).indices
                            topT = lpt.topk(args.topk, dim=-1).indices
                            mask = torch.zeros_like(lps, dtype=torch.bool)
                            rows_idx = torch.arange(
                                lps.shape[0], device=lps.device)[:, None]
                            mask[rows_idx, topS] = True
                            mask[rows_idx, topT] = True
                            ps_u = ps * mask
                            pt_u = pt * mask
                            ps_u = ps_u / ps_u.sum(-1, keepdim=True).clamp_min(1e-12)
                            pt_u = pt_u / pt_u.sum(-1, keepdim=True).clamp_min(1e-12)
                            D = (pt_u * (torch.log(pt_u + 1e-30)
                                         - torch.log(ps_u + 1e-30))).sum(-1)
                            C = pt.gather(1, topS).sum(-1)
                            d_arr[s0 + c0:s0 + c1] = D.cpu().numpy()
                            c_arr[s0 + c0:s0 + c1] = C.cpu().numpy()
                            del (lpt, lps, ps, pt, topS, topT, mask,
                                 ps_u, pt_u, D, C)
                        del ids, lt, ls
                    d_by_pi[pi] = d_arr
                    c_by_pi[pi] = c_arr
                    total_all += rr
            n_keep = max(1, int(round(args.top_frac * total_all)))
            all_d = np.concatenate([d_by_pi[pi] for pi in batch])
            all_c = np.concatenate([c_by_pi[pi] for pi in batch])
            dlo, dhi = np.quantile(all_d, [args.norm_low, args.norm_high])
            clo, chi = np.quantile(all_c, [args.norm_low, args.norm_high])
            d_hat = np.clip((all_d - dlo) / (dhi - dlo + 1e-9), 0, 1)
            c_hat = np.clip((all_c - clo) / (chi - clo + 1e-9), 0, 1)
            score = d_hat * c_hat
            keep = np.zeros(len(score), dtype=bool)
            keep[np.argsort(-score)[:n_keep]] = True
            masks = {}
            start = 0
            for pi in batch:
                rr = len(d_by_pi[pi])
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
                "step": step, "mode": "dynamic_taopd",
                "top_frac": args.top_frac,
                "topk": args.topk,
                "norm_low": args.norm_low,
                "norm_high": args.norm_high,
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
