#!/usr/bin/env python
"""Full-position KL trainer for the trajectory-refresh branching experiment.

Differences from ``train_fixed_pool_position_mask_loss.py``:

  * saves model **and AdamW optimizer state** at checkpoints, and can resume
    from a checkpoint (``--resume-dir``) or fork from one (``--init-from``);
  * trains to a **training-token budget** (``--token-budget``) in addition to
    a step count, so A/B/C branches can consume the same number of response
    tokens;
  * optionally evaluates a set of frozen prefixes at fixed token milestones
    against a cached teacher top-K distribution, writing per-position
    RKL/FKL arrays for question-clustered analysis;
  * ``--loss`` selects the trained direction: ``rkl`` (default),
    ``fkl``, or ``rkl_fkl`` (RKL + ``--fkl-weight`` * FKL).

The default loss is exactly
``mean_{t in batch} RKL(p_S(·|x_{<t}) || p_T(·|x_{<t}))`` over every response
position, matching the mask-free version of the existing fixed-pool trainer.
Setting ``--loss fkl`` instead trains
``mean_{t in batch} FKL(p_T(·|x_{<t}) || p_S(·|x_{<t}))``, the mass-covering
direction.

Examples:
  # trunk: base -> step 100, save weights + optimizer
  python -I scripts/analysis/train_fixed_pool_branch_rkl.py \
    --data .../teacher_logp.jsonl --selected .../selected_64.json \
    --model-path /models/Qwen3-1.7B --steps 100 \
    --out-dir work/trunk --save-at 100 --save-optimizer

  # branch: fork at step 100, same optimizer state, new frozen pool
  python -I ... --data work/pools/C/teacher_logp.jsonl \
    --selected work/pools/C/state_diversity/selected_64.json \
    --init-from work/trunk/step_0100 --require-optimizer \
    --token-budget 4340150 --out-dir work/branches/C \
    --eval-prefix train=work/prefixes/train_prefix.jsonl::work/prefixes/train_prefix_teacher_top128.npz \
    --eval-prefix student=work/prefixes/student_step0100.jsonl::work/prefixes/student_step0100_teacher_top128.npz \
    --eval-fracs 0,0.2,0.4,0.6,0.8,1.0
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from branch_refresh_common import (  # noqa: E402
    eval_config_specs,
    eval_prefix_cached,
    load_rows,
    load_teacher_cache,
    log,
)

TEACHER_DEFAULT = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"


def load_model(path, trainable, device="cuda"):
    from transformers import AutoModelForCausalLM

    if device == "cuda":
        kwargs = dict(torch_dtype=torch.bfloat16, device_map={"": 0},
                      attn_implementation="flash_attention_2")
    else:
        kwargs = dict(torch_dtype=torch.float32, device_map={"": "cpu"},
                      attn_implementation="sdpa")
    m = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if trainable:
        m.train()
        m.gradient_checkpointing_enable()
    else:
        m.eval()
        m.requires_grad_(False)
    return m


def rng_snapshot(py_rng):
    return {
        "python": py_rng.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": np.random.get_state(),
    }


def rng_restore(snap, py_rng):
    py_rng.setstate(snap["python"])
    torch.set_rng_state(snap["torch"])
    if torch.cuda.is_available() and snap.get("cuda"):
        torch.cuda.set_rng_state_all(snap["cuda"])
    np.random.set_state(snap["numpy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--selected", default="")
    ap.add_argument("--model-path", default="",
                    help="initial model when neither --resume-dir nor "
                         "--init-from is given")
    ap.add_argument("--init-from", default="",
                    help="fork from this checkpoint (model + optimizer), "
                         "step counter reset to 0")
    ap.add_argument("--resume-dir", default="",
                    help="resume this training segment exactly (model + "
                         "optimizer + trainer_state + RNG)")
    ap.add_argument("--require-optimizer", action="store_true")
    ap.add_argument("--teacher-path", default=TEACHER_DEFAULT)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=0,
                    help="additional steps (0 = unbounded unless token-budget)")
    ap.add_argument("--token-budget", type=int, default=0,
                    help="stop after this many response tokens (0 = use steps)")
    ap.add_argument("--loss", choices=["rkl", "fkl", "rkl_fkl"],
                    default="rkl",
                    help="trained KL direction over response positions")
    ap.add_argument("--fkl-weight", type=float, default=1.0,
                    help="FKL weight when --loss rkl_fkl")
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-at", default="",
                    help="comma-separated absolute steps to save")
    ap.add_argument("--save-optimizer", action="store_true",
                    help="save optimizer.pt with every checkpoint")
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    ap.add_argument("--eval-prefix", action="append", default=[],
                    metavar="NAME=PREFIX_JSONL::TEACHER_CACHE_NPZ")
    ap.add_argument("--eval-fracs", default="0,0.2,0.4,0.6,0.8,1.0",
                    help="token-budget fractions at which to evaluate")
    ap.add_argument("--eval-every-steps", type=int, default=0,
                    help="also evaluate every N steps (for step-based runs)")
    ap.add_argument("--eval-chunk", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = ap.parse_args()

    if not (args.resume_dir or args.init_from or args.model_path):
        raise SystemExit("provide --model-path, --init-from, or --resume-dir")
    if args.steps == 0 and args.token_budget == 0:
        raise SystemExit("provide --steps or --token-budget")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False))
    model_dir = Path(args.resume_dir or args.init_from or args.model_path)

    rows = load_rows(args.data, args.selected or None,
                     max_response=args.max_response)
    if not rows:
        raise SystemExit("no non-empty rows")
    tokens_per_epoch = sum(len(r["response_ids"]) for r in rows)
    log(f"rows={len(rows)} tokens_per_full_batch={tokens_per_epoch}")

    py_rng = random.Random(args.seed)
    order = list(range(len(rows)))
    py_rng.shuffle(order)
    ptr = 0
    start_step = 0
    tokens_seen = 0

    if args.resume_dir:
        state_path = model_dir / "trainer_state.json"
        if not state_path.exists():
            raise SystemExit(f"missing {state_path}")
        state = json.loads(state_path.read_text())
        start_step = int(state["step"])
        tokens_seen = int(state["tokens_seen"])
        order = list(state["order"])
        ptr = int(state["ptr"])
        rng_path = model_dir / "rng_state.pt"
        if rng_path.exists():
            rng_restore(torch.load(rng_path, map_location="cpu",
                                   weights_only=False), py_rng)
        log(f"resume step={start_step} tokens={tokens_seen}")

    log(f"loading student {model_dir}")
    student = load_model(str(model_dir), trainable=True, device=args.device)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    opt_path = model_dir / "optimizer.pt"
    if args.resume_dir or args.init_from:
        if opt_path.exists():
            opt_sd = torch.load(opt_path, map_location="cpu",
                                weights_only=False)
            opt.load_state_dict(opt_sd)
            del opt_sd
            log(f"loaded optimizer state {opt_path}")
        elif args.require_optimizer:
            raise SystemExit(f"--require-optimizer set but {opt_path} missing")
        else:
            log(f"WARNING: {opt_path} missing; optimizer starts fresh")

    log("loading teacher")
    teacher = load_model(args.teacher_path, trainable=False, device=args.device)

    eval_sets = []
    for spec in eval_config_specs(args.eval_prefix):
        eval_sets.append({
            "name": spec["name"],
            "rows": load_rows(spec["prefix"]),
            "cache": load_teacher_cache(spec["cache"]),
        })
        log(f"eval set {spec['name']}: rows={len(eval_sets[-1]['rows'])} "
            f"positions={int(eval_sets[-1]['cache']['offsets'][-1])}")
    eval_dir = out_dir / "eval"
    if eval_sets:
        eval_dir.mkdir(parents=True, exist_ok=True)
    eval_metrics_path = out_dir / "eval_metrics.jsonl"
    eval_fh = open(eval_metrics_path, "a" if args.resume_dir else "w")

    def run_eval(tag):
        if not eval_sets:
            return
        student.eval()
        student.gradient_checkpointing_disable()
        for es in eval_sets:
            res = eval_prefix_cached(
                student, es["rows"], es["cache"], chunk=args.eval_chunk,
                segment=args.segment, device=args.device,
                collect_positions=True)
            np.savez_compressed(
                eval_dir / f"{es['name']}_{tag}.npz",
                rkl=res["rkl"], fkl=res["fkl"],
                offsets=res["offsets"], lengths=res["lengths"])
            rec = {
                "tag": tag, "step": step, "tokens_seen": tokens_seen,
                "set": es["name"], "rkl": res["rkl_mean"],
                "fkl": res["fkl_mean"], "n_positions": res["n_positions"],
                "npz": str(eval_dir / f"{es['name']}_{tag}.npz"),
            }
            eval_fh.write(json.dumps(rec) + "\n")
            eval_fh.flush()
            log(f"eval {es['name']} @{tag}: rkl={res['rkl_mean']:.6f} "
                f"fkl={res['fkl_mean']:.6f} n={res['n_positions']}")
        student.train()
        student.gradient_checkpointing_enable()

    def save_checkpoint(tag_step, save_optimizer):
        ckpt = out_dir / f"step_{tag_step:04d}"
        ckpt.mkdir(parents=True, exist_ok=True)
        log(f"saving checkpoint {ckpt} "
            f"(optimizer={'yes' if save_optimizer else 'no'})")
        student.save_pretrained(ckpt, safe_serialization=True)
        tokenizer.save_pretrained(ckpt)
        if save_optimizer:
            torch.save(opt.state_dict(), ckpt / "optimizer.pt")
        state = {
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "order": [int(i) for i in order],
            "ptr": int(ptr),
            "seed": args.seed,
            "data": args.data,
            "selected": args.selected,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "config": vars(args),
        }
        (ckpt / "trainer_state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False))
        torch.save(rng_snapshot(py_rng), ckpt / "rng_state.pt")
        return ckpt

    # ---- initial evaluation (token milestone 0) ---------------------------
    fracs = [float(x) for x in args.eval_fracs.split(",") if x.strip() != ""]
    milestones = []
    if eval_sets and args.token_budget > 0:
        milestones = sorted(set(max(0, int(round(f * args.token_budget)))
                                for f in fracs))
    elif eval_sets and args.steps > 0:
        milestones = sorted(set(max(0, int(round(f * args.steps)))
                                for f in fracs))
    mile_idx = 0
    step = start_step
    if eval_sets and milestones and milestones[0] <= tokens_seen:
        run_eval(f"step{step:04d}")
        while mile_idx < len(milestones) and milestones[mile_idx] <= tokens_seen:
            mile_idx += 1

    save_at = set()
    if args.save_at.strip():
        save_at = {int(x) for x in args.save_at.split(",") if x.strip()}

    t0 = time.time()
    metrics_path = out_dir / "metrics.jsonl"
    fm = open(metrics_path, "a" if args.resume_dir else "w")
    rkl_all_sum = fkl_all_sum = loss_all_sum = 0.0
    n_all = 0
    step_limit = start_step + args.steps if args.steps > 0 else None

    while True:
        if step_limit is not None and step >= step_limit:
            break
        if args.token_budget > 0 and tokens_seen >= args.token_budget:
            break
        step += 1
        batch = []
        while len(batch) < args.batch_size:
            if ptr >= len(order):
                py_rng.shuffle(order)
                ptr = 0
            batch.append(order[ptr])
            ptr += 1
        total_tokens = sum(len(rows[i]["response_ids"]) for i in batch)
        opt.zero_grad()
        rkl_sum = fkl_sum = loss_step_sum = 0.0
        for pi in batch:
            r = rows[pi]
            rr = len(r["response_ids"])
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor([r["prompt_ids"] + r["response_ids"][:s1]],
                                   dtype=torch.long, device=args.device)
                with torch.no_grad():
                    lt = teacher(input_ids=ids, logits_to_keep=L + 1
                                 ).logits[0, :L, :]
                ls = student(input_ids=ids, logits_to_keep=L + 1
                             ).logits[0, :L, :]
                loss_sum = ls.new_zeros(())
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                    lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                    pt = lpt.exp()
                    if args.loss == "rkl":
                        ps = lps.exp()
                        rkl_pos = (ps * (lps - lpt)).sum(-1)
                        loss_pos = rkl_pos
                        fkl_pos = (pt * (lpt - lps.detach())).sum(-1)
                    elif args.loss == "fkl":
                        fkl_pos = (pt * (lpt - lps)).sum(-1)
                        loss_pos = fkl_pos
                        ps = lps.detach().exp()
                        rkl_pos = (ps * (lps.detach() - lpt)).sum(-1)
                    else:  # rkl_fkl
                        ps = lps.exp()
                        rkl_pos = (ps * (lps - lpt)).sum(-1)
                        fkl_pos = (pt * (lpt - lps)).sum(-1)
                        loss_pos = rkl_pos + args.fkl_weight * fkl_pos
                    loss_sum = loss_sum + loss_pos.sum()
                    rkl_sum += float(rkl_pos.detach().sum())
                    fkl_sum += float(fkl_pos.detach().sum())
                    del lpt, lps, ps, pt, rkl_pos, fkl_pos, loss_pos
                (loss_sum / total_tokens).backward()
                loss_step_sum += float(loss_sum.detach())
                del ids, lt, ls, loss_sum
        torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        opt.step()
        tokens_seen += total_tokens
        rkl_all_sum += rkl_sum
        fkl_all_sum += fkl_sum
        loss_all_sum += loss_step_sum
        n_all += total_tokens

        rec = {
            "step": step, "tokens_seen": int(tokens_seen),
            "batch_tokens": int(total_tokens),
            "mean_loss_all": loss_step_sum / max(total_tokens, 1),
            "mean_rkl_all": rkl_sum / max(total_tokens, 1),
            "mean_fkl_all": fkl_sum / max(total_tokens, 1),
            "elapsed_s": float(time.time() - t0),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        fm.write(json.dumps(rec) + "\n")
        fm.flush()
        if (step - start_step) % args.log_every == 0:
            log(f"step {step} tokens={tokens_seen} "
                f"loss={rec['mean_loss_all']:.5f} "
                f"rkl={rec['mean_rkl_all']:.5f} "
                f"fkl={rec['mean_fkl_all']:.5f} "
                f"elapsed={rec['elapsed_s']:.0f}s")

        if args.eval_every_steps and step % args.eval_every_steps == 0:
            run_eval(f"step{step:04d}")
        crossed = 0
        while (milestones and mile_idx < len(milestones)
               and tokens_seen >= milestones[mile_idx]):
            mile_idx += 1
            crossed += 1
        if crossed:
            # Evaluate once at the step boundary that crossed one or more
            # milestones; the curve records the actual tokens seen.
            run_eval(f"step{step:04d}_tok{tokens_seen}")
        if step in save_at:
            save_checkpoint(step, args.save_optimizer)

    if args.save_final and step not in save_at:
        save_checkpoint(step, args.save_optimizer)
    final = {
        "final_step": int(step),
        "tokens_seen": int(tokens_seen),
        "loss": args.loss,
        "fkl_weight": args.fkl_weight,
        "mean_loss_all": loss_all_sum / max(n_all, 1),
        "mean_rkl_all": rkl_all_sum / max(n_all, 1),
        "mean_fkl_all": fkl_all_sum / max(n_all, 1),
        "steps_run": int(step - start_step),
        "token_budget": args.token_budget,
        "checkpoint": str(out_dir / f"step_{step:04d}"),
    }
    (out_dir / "final.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False))
    eval_fh.close()
    fm.close()
    log(f"final: {json.dumps(final)}")

    del student, teacher, opt
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
