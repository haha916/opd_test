#!/usr/bin/env python
"""TIDE (arXiv 2608.09836) on the fixed 64-trajectory pool.

Two independent branches per batch:

  a_t = log p_T(o_t|s_t) - log p_S(o_t|s_t)
  excess: a_t<0, e_t=max(-a_t,0); keep top rho_exc by e_t
          L_exc = -(1/N) sum sg[2(exp(a_t/2)-1)] log p_S(o_t|s_t)
  deficit: d_t = sum_{v in TopK_T} pbar_T(v) log(pbar_T(v)/p_S(v|s_t))
          keep top rho_def by d_t
          L_def = -(1/N) sum sum_v pbar_T(v) log p_S(v|s_t)

  L = L_exc + lambda * L_def

N is the number of valid response positions in the batch (not the selected
count).  Thresholds are batch quantiles over all positions.  Defaults follow
the paper: K=16, rho_exc=rho_def=0.2, lambda=1.0.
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
        attn_implementation="flash_attention_2")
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
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--rho-exc", type=float, default=0.2)
    ap.add_argument("--rho-def", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    config = {
        "mode": "tide", "topk": args.topk,
        "rho_exc": args.rho_exc, "rho_def": args.rho_def, "lam": args.lam,
        "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment,
        "loss": "TIDE: Hellinger-shaped excess + lambda*teacher-topK deficit",
        "weights_saved": bool(args.save_final),
    }
    with open(out / "config.json", "w") as f:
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
    metrics_path = out / "metrics.jsonl"
    last = None

    for step in range(1, args.steps + 1):
        batch = []
        while len(batch) < args.batch_size:
            if ptr >= len(order):
                rng.shuffle(order); ptr = 0
            batch.append(order[ptr]); ptr += 1

        # ---- pass 1: batch-wide excess/deficit scores + thresholds ----
        arrays = {}
        e_list = []
        d_list = []
        total_all = 0
        student.eval()
        student.gradient_checkpointing_disable()
        with torch.no_grad():
            for pi in batch:
                r = rows[pi]
                rr = len(r["response_ids"])
                a_arr = np.zeros(rr, dtype=np.float32)
                e_arr = np.zeros(rr, dtype=np.float32)
                d_arr = np.zeros(rr, dtype=np.float32)
                for s0 in range(0, rr, args.segment):
                    s1 = min(rr, s0 + args.segment)
                    L = s1 - s0
                    ids = torch.tensor([r["prompt_ids"] + r["response_ids"][:s1]],
                                       dtype=torch.long, device="cuda")
                    lt = teacher(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                    ls = student(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                    for c0 in range(0, L, args.chunk):
                        c1 = min(L, c0 + args.chunk)
                        lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                        lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                        y = torch.tensor(
                            r["response_ids"][s0 + c0:s0 + c1],
                            dtype=torch.long, device="cuda")
                        ly_t = lpt.gather(1, y[:, None]).squeeze(1)
                        ly_s = lps.gather(1, y[:, None]).squeeze(1)
                        a = ly_t - ly_s
                        e = torch.clamp(-a, min=0.0)
                        topv, topi = lpt.topk(args.topk, dim=-1)
                        pbar = topv.exp()
                        pbar = pbar / pbar.sum(-1, keepdim=True).clamp_min(1e-12)
                        lps_top = lps.gather(1, topi)
                        d = (pbar * (torch.log(pbar.clamp_min(1e-30))
                                     - lps_top)).sum(-1)
                        sl = slice(s0 + c0, s0 + c1)
                        a_arr[sl] = a.cpu().numpy()
                        e_arr[sl] = e.cpu().numpy()
                        d_arr[sl] = d.cpu().numpy()
                        del lpt, lps, y, ly_t, ly_s, a, e, topv, topi, pbar, lps_top, d
                    del ids, lt, ls
                arrays[pi] = (a_arr, e_arr, d_arr)
                e_list.append(e_arr)
                d_list.append(d_arr)
                total_all += rr
        e_all = np.concatenate(e_list) if e_list else np.zeros(1, np.float32)
        d_all = np.concatenate(d_list) if d_list else np.zeros(1, np.float32)
        tau_e = float(np.quantile(e_all, 1.0 - args.rho_exc))
        tau_d = float(np.quantile(d_all, 1.0 - args.rho_def))

        masks_exc = {}
        masks_def = {}
        n_exc = n_def = n_both = 0
        for pi in batch:
            a_arr, e_arr, d_arr = arrays[pi]
            me = (a_arr < 0.0) & (e_arr >= tau_e)
            md = d_arr >= tau_d
            masks_exc[pi] = me
            masks_def[pi] = md
            n_exc += int(me.sum())
            n_def += int(md.sum())
            n_both += int((me & md).sum())
        if n_exc + n_def == 0:
            raise SystemExit(f"step {step}: no TIDE positions selected")

        # ---- pass 2: TIDE loss ----
        student.train()
        student.gradient_checkpointing_enable()
        opt.zero_grad()
        exc_total = def_total = loss_total = 0.0
        for pi in batch:
            r = rows[pi]
            rr = len(r["response_ids"])
            me = masks_exc[pi]; md = masks_def[pi]
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor([r["prompt_ids"] + r["response_ids"][:s1]],
                                   dtype=torch.long, device="cuda")
                with torch.no_grad():
                    lt = teacher(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                ls = student(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                seg_loss = ls.new_zeros(())
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                    lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                    y = torch.tensor(r["response_ids"][s0 + c0:s0 + c1],
                                     dtype=torch.long, device="cuda")
                    me_t = torch.from_numpy(me[s0 + c0:s0 + c1]).to("cuda")
                    md_t = torch.from_numpy(md[s0 + c0:s0 + c1]).to("cuda")
                    if me_t.any():
                        ly_t = lpt.gather(1, y[:, None]).squeeze(1)
                        ly_s = lps.gather(1, y[:, None]).squeeze(1)
                        a = ly_t - ly_s
                        h = 2.0 * (torch.exp(a / 2.0) - 1.0)
                        exc = -(h.detach() * ly_s * me_t.to(ly_s.dtype)).sum()
                        seg_loss = seg_loss + exc
                        exc_total += float(exc.detach())
                    if md_t.any():
                        topv, topi = lpt.topk(args.topk, dim=-1)
                        pbar = topv.exp()
                        pbar = pbar / pbar.sum(-1, keepdim=True).clamp_min(1e-12)
                        lps_top = lps.gather(1, topi)
                        dpos = -(pbar * lps_top).sum(-1)
                        df = (dpos * md_t.to(dpos.dtype)).sum()
                        seg_loss = seg_loss + args.lam * df
                        def_total += float(df.detach())
                    del lpt, lps, y, me_t, md_t
                if seg_loss.requires_grad:
                    (seg_loss / total_all).backward()
                loss_total += float(seg_loss.detach())
                del ids, lt, ls, seg_loss

        torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        opt.step()

        rec = {
            "step": step, "mode": "tide",
            "topk": args.topk, "rho_exc": args.rho_exc,
            "rho_def": args.rho_def, "lam": args.lam,
            "n_positions_all": int(total_all),
            "n_excess": int(n_exc), "n_deficit": int(n_def),
            "n_both": int(n_both),
            "frac_excess": n_exc / max(total_all, 1),
            "frac_deficit": n_def / max(total_all, 1),
            "tau_exc": tau_e, "tau_def": tau_d,
            "mean_exc_loss": exc_total / max(total_all, 1),
            "mean_def_loss": def_total / max(total_all, 1),
            "mean_train_loss": loss_total / max(total_all, 1),
            "elapsed_s": float(time.time() - t0),
        }
        with open(metrics_path, "a") as fm:
            fm.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1:
            log(f"step {step}/{args.steps} exc={n_exc} def={n_def} "
                f"both={n_both} loss={rec['mean_train_loss']:.5f} "
                f"elapsed={rec['elapsed_s']:.0f}s")
        last = rec

    if args.save_final:
        ckpt = out / f"step_{args.steps:04d}"
        log(f"saving checkpoint to {ckpt}")
        student.save_pretrained(ckpt, safe_serialization=True)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model_path).save_pretrained(ckpt)
    del student, teacher
    gc.collect(); torch.cuda.empty_cache()
    log(f"done; out={out}")


if __name__ == "__main__":
    main()
