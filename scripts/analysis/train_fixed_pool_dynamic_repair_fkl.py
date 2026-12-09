#!/usr/bin/env python
"""FKL training restricted to a fixed cohort, with a dynamic active mask.

The cohort comes from ``build_common_hard_mask.py``: positions that were
deficient at the base student and that both the full-position FKL-200 and
t5s5-200 arms still fail to cover (teacher token p_T > tau_T with student
p_S < tau_S at step 200).

At every step the active set is recomputed from the *current* student:

    active = cohort & exists_v [ p_T(v) > tau_T and p_S(v) < tau_S ]

and the loss is the full-vocabulary FKL at active positions, normalized by
the number of active positions in the batch.  Positions that get repaired
drop out automatically, so the per-step selected count is also the direct
measurement of how much of the cohort remains unfixed.

This is the dynamic-mask version (the cohort itself is fixed by the prior
analysis, but the set actually trained on tracks the current model), as with
the other dynamic arms.

Two passes per step:
  1. no-grad: compute the active mask;
  2. grad: FKL at active positions, normalized by the active count.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--flag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-dir", default=None,
                    help="where to write model weights (default: out-dir)")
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
    ap.add_argument("--tau-teacher", type=float, default=0.05)
    ap.add_argument("--tau-student", type=float, default=0.05)
    ap.add_argument("--selection", choices=["dynamic", "static"],
                    default="dynamic",
                    help="dynamic: active = cohort & currently unsat each step; "
                         "static: always the whole cohort")
    ap.add_argument("--stop-empty", action="store_true", default=True)
    ap.add_argument("--no-stop-empty", dest="stop_empty", action="store_false")
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    ap.add_argument("--save-every", type=int, default=0,
                    help="save a checkpoint every N steps (0 = only final)")
    ap.add_argument("--keep-last-only", action="store_true", default=False,
                    help="delete the previous checkpoint after saving a new one")
    ap.add_argument("--stop-plateau-window", type=int, default=0,
                    help="stop when the active count dropped by less than "
                         "--stop-plateau-min-drop-frac * cohort over the last "
                         "N steps (0 = never check)")
    ap.add_argument("--stop-plateau-min-drop-frac", type=float, default=0.003,
                    help="minimum repair fraction over the window; below it "
                         "the run is treated as plateaued")
    ap.add_argument("--stop-plateau-min-step", type=int, default=20,
                    help="do not apply the plateau rule before this step")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    pz = np.load(args.positions_npz)
    flag = pz[args.flag].astype(bool)
    by_traj = {}
    for t, p, f in zip(pz["traj"], pz["pos"], flag):
        if f:
            by_traj.setdefault(int(t), []).append(int(p))
    cohort_masks = []
    n_eligible = 0
    for pi, r in enumerate(rows):
        rr = len(r["response_ids"])
        m = np.zeros(rr, dtype=bool)
        for p in by_traj.get(pi, []):
            if 0 <= p < rr:
                m[p] = True
        cohort_masks.append(m)
        n_eligible += int(m.sum())
    if n_eligible == 0:
        raise SystemExit(f"flag {args.flag!r} selects no positions")
    log(f"flag={args.flag} cohort={n_eligible} "
        f"trajectories={sum(int(m.any()) for m in cohort_masks)}/{len(rows)} "
        f"selection={args.selection}")

    config = {
        "data": str(args.data), "selected": str(args.selected),
        "positions_npz": str(args.positions_npz), "flag": args.flag,
        "n_cohort": n_eligible,
        "selection": args.selection,
        "tau_teacher": args.tau_teacher, "tau_student": args.tau_student,
        "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment,
        "loss": ("FKL at active cohort positions, normalized by the active "
                 "count" if args.selection == "dynamic" else
                 "FKL at all cohort positions, normalized by the cohort count"),
        "weights_saved": bool(args.save_final) or args.save_every > 0,
        "save_every": args.save_every,
        "keep_last_only": args.keep_last_only,
        "stop_plateau_window": args.stop_plateau_window,
        "stop_plateau_min_drop_frac": args.stop_plateau_min_drop_frac,
        "stop_plateau_min_step": args.stop_plateau_min_step,
        "ckpt_dir": str(ckpt_dir),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(out_dir / "mask.json", "w") as f:
        json.dump({str(pi): [int(p) for p in np.where(m)[0]]
                   for pi, m in enumerate(cohort_masks)}, f)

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

    def save_checkpoint(step):
        ckpt = ckpt_dir / f"step_{step:04d}"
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
        step = 0
        sel_history = []
        for step in range(1, args.steps + 1):
            batch = []
            while len(batch) < args.batch_size:
                if ptr >= len(order):
                    rng.shuffle(order); ptr = 0
                batch.append(order[ptr]); ptr += 1
            total_all = sum(len(rows[i]["response_ids"]) for i in batch)
            total_eligible = sum(int(cohort_masks[i].sum()) for i in batch)

            # ---- pass 1: dynamic active mask from current student ----
            active = {}
            total_sel = 0
            if args.selection == "static":
                for pi in batch:
                    active[pi] = cohort_masks[pi]
                    total_sel += int(cohort_masks[pi].sum())
            else:
                student.eval()
                student.gradient_checkpointing_disable()
                with torch.no_grad():
                    for pi in batch:
                        r = rows[pi]
                        rr = len(r["response_ids"])
                        cohort = cohort_masks[pi]
                        m = np.zeros(rr, dtype=bool)
                        if cohort.any():
                            for s0 in range(0, rr, args.segment):
                                s1 = min(rr, s0 + args.segment)
                                L = s1 - s0
                                if not cohort[s0:s1].any():
                                    continue
                                ids = torch.tensor(
                                    [r["prompt_ids"] + r["response_ids"][:s1]],
                                    dtype=torch.long, device="cuda")
                                lt = teacher(
                                    input_ids=ids,
                                    logits_to_keep=L + 1).logits[0, :L, :]
                                ls = student(
                                    input_ids=ids,
                                    logits_to_keep=L + 1).logits[0, :L, :]
                                for c0 in range(0, L, args.chunk):
                                    c1 = min(L, c0 + args.chunk)
                                    lpt = torch.log_softmax(
                                        lt[c0:c1].float(), dim=-1)
                                    lps = torch.log_softmax(
                                        ls[c0:c1].float(), dim=-1)
                                    sel = (((lpt > np.log(args.tau_teacher))
                                            & (lps < np.log(args.tau_student)))
                                           .any(-1)).cpu().numpy()
                                    m[s0 + c0:s0 + c1] = sel
                                    del lpt, lps, sel
                                del ids, lt, ls
                        m &= cohort
                        active[pi] = m
                        total_sel += int(m.sum())
                        del m
            if total_sel == 0:
                log(f"step {step}: no active positions left")
                rec = {
                    "step": step, "mode": "dynamic_repair_fkl",
                    "selection": args.selection,
                    "n_positions_all": int(total_all),
                    "n_cohort": int(total_eligible),
                    "n_positions_selected": 0,
                    "selected_frac_all": 0.0,
                    "selected_frac_cohort": 0.0,
                    "mean_fkl_selected": 0.0,
                    "mean_fkl_cohort": 0.0,
                    "mean_fkl_all": 0.0,
                    "mean_rkl_selected": 0.0,
                    "mean_rkl_all": 0.0,
                    "elapsed_s": float(time.time() - t0),
                    "checkpoint": None, "stop_empty": True,
                }
                if args.save_final:
                    rec["checkpoint"] = str(save_checkpoint(step))
                fm.write(json.dumps(rec) + "\n"); fm.flush()
                last_ckpt = rec["checkpoint"]
                break
            if args.selection == "dynamic":
                log(f"step {step}: active={total_sel}/{total_eligible} "
                    f"cohort ({100*total_sel/max(total_eligible,1):.1f}%)")

            student.train()
            student.gradient_checkpointing_enable()

            # ---- pass 2: grad pass with fixed active mask ----
            opt.zero_grad()
            train_sum = 0.0
            fkl_sel_sum = rkl_sel_sum = 0.0
            fkl_coh_sum = rkl_coh_sum = 0.0
            fkl_all_sum = rkl_all_sum = 0.0
            for pi in batch:
                r = rows[pi]
                rr = len(r["response_ids"])
                mask = active[pi]
                cohort = cohort_masks[pi]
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
                        fkl_pos = (pt * (lpt - lps)).sum(-1)
                        with torch.no_grad():
                            rkl_pos = (ps * (lps - lpt)).sum(-1)
                            fkl_sel_sum += float(
                                fkl_pos[mask[s0 + c0:s0 + c1]].sum())
                            rkl_sel_sum += float(
                                rkl_pos[mask[s0 + c0:s0 + c1]].sum())
                            fkl_coh_sum += float(
                                fkl_pos[cohort[s0 + c0:s0 + c1]].sum())
                            rkl_coh_sum += float(
                                rkl_pos[cohort[s0 + c0:s0 + c1]].sum())
                            fkl_all_sum += float(fkl_pos.sum())
                            rkl_all_sum += float(rkl_pos.sum())
                        m = torch.tensor(
                            mask[s0 + c0:s0 + c1], dtype=torch.bool,
                            device="cuda")
                        if m.any():
                            loss_sum = loss_sum + fkl_pos[m].sum()
                        del lpt, lps, ps, pt, fkl_pos, rkl_pos
                    if mask[s0:s1].any():
                        (loss_sum / total_sel).backward()
                    train_sum += float(loss_sum.detach())
                    del ids, lt, ls, loss_sum
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            opt.step()

            rec = {
                "step": step, "mode": "dynamic_repair_fkl",
                "selection": args.selection,
                "n_positions_all": int(total_all),
                "n_cohort": int(total_eligible),
                "n_positions_selected": int(total_sel),
                "selected_frac_all": total_sel / max(total_all, 1),
                "selected_frac_cohort": total_sel / max(total_eligible, 1),
                "mean_fkl_selected": train_sum / max(total_sel, 1),
                "mean_fkl_cohort": fkl_coh_sum / max(total_eligible, 1),
                "mean_fkl_all": fkl_all_sum / max(total_all, 1),
                "mean_rkl_selected": rkl_sel_sum / max(total_sel, 1),
                "mean_rkl_cohort": rkl_coh_sum / max(total_eligible, 1),
                "mean_rkl_all": rkl_all_sum / max(total_all, 1),
                "elapsed_s": float(time.time() - t0),
                "checkpoint": None, "stop_empty": False,
            }
            plateau = False
            if (args.stop_plateau_window > 0
                    and step >= args.stop_plateau_min_step
                    and len(sel_history) >= args.stop_plateau_window):
                drop = (sel_history[-args.stop_plateau_window] - total_sel)
                plateau = (drop <= args.stop_plateau_min_drop_frac
                           * max(n_eligible, 1))
            rec["stop_plateau"] = bool(plateau)
            save_now = ((step == args.steps and args.save_final)
                        or plateau
                        or (args.save_every > 0
                            and step % args.save_every == 0))
            ckpt = None
            if save_now:
                ckpt = save_checkpoint(step)
                last_ckpt = ckpt
            rec["checkpoint"] = str(ckpt) if ckpt else None
            fm.write(json.dumps(rec) + "\n"); fm.flush()
            if step % 5 == 0 or step == 1 or save_now:
                log(f"step {step}/{args.steps} sel={total_sel}/{total_all} "
                    f"({100*total_sel/max(total_all,1):.2f}% all, "
                    f"{100*rec['selected_frac_cohort']:.1f}% cohort) "
                    f"fkl_sel={rec['mean_fkl_selected']:.5f} "
                    f"fkl_coh={rec['mean_fkl_cohort']:.5f} "
                    f"fkl_all={rec['mean_fkl_all']:.5f} "
                    f"elapsed={rec['elapsed_s']:.0f}s"
                    + (" STOP_PLATEAU" if plateau else ""))
            sel_history.append(total_sel)
            if plateau:
                log(f"stop: active count dropped by <= "
                    f"{args.stop_plateau_min_drop_frac:.3%} of cohort over "
                    f"the last {args.stop_plateau_window} steps")
                break
            del active

    if last_ckpt is None and args.save_final:
        last_ckpt = save_checkpoint(step)
    final = {
        "final_step": int(step),
        "final_checkpoint": str(last_ckpt) if last_ckpt else None,
        "last_selected_count": int(rec["n_positions_selected"]),
        "last_selected_frac_cohort": float(rec["selected_frac_cohort"]),
        "stopped_empty": bool(rec.get("stop_empty", False)),
        "stopped_plateau": bool(rec.get("stop_plateau", False)),
        "sel_history_last": [int(x) for x in sel_history[-20:]],
        "lr": args.lr,
    }
    with open(out_dir / "final.json", "w") as f:
        json.dump(final, f, indent=2)
    log(f"final: {json.dumps(final)}")
    del student, teacher
    gc.collect(); torch.cuda.empty_cache()
    log(f"done; out={out_dir}")


if __name__ == "__main__":
    main()
