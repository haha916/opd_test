#!/usr/bin/env python
"""Fixed-pool RKL training with a *dynamic* current-RKL mask.

At every step and every response position, compute the current full-vocabulary
forward RKL

    RKL = sum_v p_S(v) (log p_S(v) - log p_T(v))

and select positions with RKL > ``--rkl-threshold`` (default 0.2).  The mask is
recomputed from the current student at every step, unlike the static shape
masks (which were fixed from step 1).

Because the number of selected positions is only known after the whole batch
is seen, each step runs two passes:
  1. no-grad pass: compute current RKL and the mask for every position;
  2. grad pass: RKL at masked positions, normalized by the step's total
     selected count.

All other settings match ``train_fixed_pool_position_mask.py`` (same rows,
optimizer, seed, batch order).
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
    ap.add_argument("--rkl-threshold", type=float, default=0.2,
                    help="select positions with current full-vocab RKL > this")
    ap.add_argument("--require-top1-match", action="store_true", default=False,
                    help="also require argmax(p_S) == argmax(p_T)")
    ap.add_argument("--extra-fkl-uncovered", action="store_true", default=False,
                    help="at selected positions, add FKL if any teacher token "
                         "with p_T > --fkl-uncovered-threshold has "
                         "p_S < --fkl-uncovered-threshold")
    ap.add_argument("--fkl-uncovered-threshold", type=float, default=0.05,
                    help="teacher/student probability threshold for the extra FKL")
    ap.add_argument("--fkl-alpha", type=float, default=1.0,
                    help="weight of the extra FKL term")
    ap.add_argument("--exclude-uncovered", action="store_true", default=False,
                    help="train RKL at all positions except those where any "
                         "teacher token with p_T > --uncovered-teacher-threshold "
                         "has p_S < --uncovered-student-threshold")
    ap.add_argument("--uncovered-teacher-threshold", type=float, default=0.05,
                    help="teacher threshold for --exclude-uncovered")
    ap.add_argument("--uncovered-student-threshold", type=float, default=0.01,
                    help="student threshold for --exclude-uncovered")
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

    if args.exclude_uncovered and args.extra_fkl_uncovered:
        raise SystemExit("--exclude-uncovered and --extra-fkl-uncovered are "
                         "mutually exclusive")
    if args.exclude_uncovered:
        mode = "rkl_exclude_uncovered"
    else:
        mode = ("dynamic_rkl_top1" if args.require_top1_match
                else "dynamic_rkl")
        if args.extra_fkl_uncovered:
            mode += "_extra_fkl"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    if args.exclude_uncovered:
        loss_desc = ("RKL at all positions except those where any teacher "
                     f"token p_T>{args.uncovered_teacher_threshold} has "
                     f"p_S<{args.uncovered_student_threshold} "
                     "(recomputed each step)")
    else:
        loss_desc = ("RKL at positions with current full-vocab RKL > "
                     f"{args.rkl_threshold}"
                     + (" and argmax(p_S)==argmax(p_T)"
                        if args.require_top1_match else "")
                     + (" + alpha*FKL if any teacher token p_T>"
                        f"{args.fkl_uncovered_threshold} has p_S<"
                        f"{args.fkl_uncovered_threshold}"
                        if args.extra_fkl_uncovered else "")
                     + " (recomputed each step)")

    config = {
        "data": str(args.data), "selected": str(args.selected),
        "mode": mode,
        "rkl_threshold": args.rkl_threshold,
        "require_top1_match": bool(args.require_top1_match),
        "extra_fkl_uncovered": bool(args.extra_fkl_uncovered),
        "fkl_uncovered_threshold": args.fkl_uncovered_threshold,
        "fkl_alpha": args.fkl_alpha,
        "exclude_uncovered": bool(args.exclude_uncovered),
        "uncovered_teacher_threshold": args.uncovered_teacher_threshold,
        "uncovered_student_threshold": args.uncovered_student_threshold,
        "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment,
        "loss": loss_desc,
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

            # ---- pass 1: dynamic mask from current student ----
            masks = {}
            total_all = 0
            total_sel = 0
            n_uncovered = 0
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
                            ps = lps.exp()
                            pt = lpt.exp()
                            rkl_pos = (ps * (lps - lpt)).sum(-1)
                            if args.exclude_uncovered:
                                unc = ((pt > args.uncovered_teacher_threshold)
                                       & (ps < args.uncovered_student_threshold)
                                       ).any(-1)
                                sel = ~unc
                                n_uncovered += int(unc.sum())
                            else:
                                sel = rkl_pos > args.rkl_threshold
                                if args.require_top1_match:
                                    sel = sel & (lps.argmax(-1)
                                                 == lpt.argmax(-1))
                            m[s0 + c0:s0 + c1] = sel.cpu().numpy()
                            del lpt, lps, ps, pt, rkl_pos, sel
                        del ids, lt, ls
                    masks[pi] = m
                    total_all += rr
                    total_sel += int(m.sum())
            if total_sel == 0:
                raise SystemExit(f"step {step}: no positions selected")
            student.train()
            student.gradient_checkpointing_enable()

            # ---- pass 2: grad pass with fixed mask ----
            opt.zero_grad()
            train_sum = 0.0
            rkl_all_sum = fkl_all_sum = 0.0
            rkl_sel_sum = fkl_sel_sum = 0.0
            n_extra = 0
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
                        if args.extra_fkl_uncovered:
                            # keep gradient through lps for the extra FKL term
                            fkl_pos = (pt * (lpt - lps)).sum(-1)
                            unc = ((pt > args.fkl_uncovered_threshold) &
                                   (ps < args.fkl_uncovered_threshold)).any(-1)
                            loss_pos = (rkl_pos + args.fkl_alpha * fkl_pos
                                        * unc.to(fkl_pos.dtype))
                        else:
                            with torch.no_grad():
                                fkl_pos = (pt * (lpt - lps.detach())).sum(-1)
                            unc = None
                            loss_pos = rkl_pos
                        m = torch.tensor(
                            mask[s0 + c0:s0 + c1], dtype=torch.bool,
                            device="cuda")
                        if m.any():
                            loss_sum = loss_sum + loss_pos[m].sum()
                            rkl_sel_sum += float(rkl_pos.detach()[m].sum())
                            fkl_sel_sum += float(fkl_pos.detach()[m].sum())
                            if unc is not None:
                                n_extra += int(unc[m].sum())
                        rkl_all_sum += float(rkl_pos.detach().sum())
                        fkl_all_sum += float(fkl_pos.detach().sum())
                        del lpt, lps, ps, pt, rkl_pos, fkl_pos, loss_pos, unc
                    if mask[s0:s1].any():
                        (loss_sum / total_sel).backward()
                    train_sum += float(loss_sum.detach())
                    del ids, lt, ls, loss_sum
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            opt.step()

            rec = {
                "step": step,
                "mode": mode,
                "rkl_threshold": args.rkl_threshold,
                "require_top1_match": bool(args.require_top1_match),
                "extra_fkl_uncovered": bool(args.extra_fkl_uncovered),
                "fkl_uncovered_threshold": args.fkl_uncovered_threshold,
                "fkl_alpha": args.fkl_alpha,
                "n_positions_all": int(total_all),
                "n_positions_selected": int(total_sel),
                "selected_frac": total_sel / max(total_all, 1),
                "exclude_uncovered": bool(args.exclude_uncovered),
                "n_positions_uncovered": int(n_uncovered),
                "uncovered_frac": n_uncovered / max(total_all, 1),
                "mean_train_loss_selected": train_sum / max(total_sel, 1),
                "mean_rkl_selected": rkl_sel_sum / max(total_sel, 1),
                "mean_rkl_all": rkl_all_sum / max(total_all, 1),
                "mean_fkl_selected": fkl_sel_sum / max(total_sel, 1),
                "mean_fkl_all": fkl_all_sum / max(total_all, 1),
                "n_extra_fkl_selected": int(n_extra),
                "frac_extra_fkl_selected": n_extra / max(total_sel, 1),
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
                extra = (f"unc={rec['uncovered_frac']*100:.1f}% "
                         if args.exclude_uncovered else
                         f"extra={rec['frac_extra_fkl_selected']*100:.1f}% ")
                log(f"step {step}/{args.steps} sel={total_sel}/{total_all} "
                    f"({100*total_sel/total_all:.1f}%) "
                    f"rkl_sel={rec['mean_rkl_selected']:.5f} "
                    f"rkl_all={rec['mean_rkl_all']:.5f} "
                    f"{extra}"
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
