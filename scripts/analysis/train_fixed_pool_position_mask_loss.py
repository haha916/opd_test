#!/usr/bin/env python
"""Train the fixed 64-trajectory pool with RKL only at masked positions.

The mask comes from an ``initial_partial_positions.npz``-style file: every
recorded position has a boolean flag (e.g. ``nt2_nm1_kl1``).  Only positions
with that flag contribute to the loss; all positions are still used for the
monitoring metrics.

Example:
  python scripts/analysis/train_fixed_pool_position_mask.py \
    --positions-npz outputs/long_run_20261112/rkl/initial_partial_positions.npz \
    --flag nt2_nm1_kl1 --steps 50 --out-dir outputs/pilot_nt2_nm1_kl1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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


def zc_conflict_rows(lps_rows, lpt_rows, topk, minforce_frac=0.05,
                     afr_frac=0.05):
    """Band check on detached full-vocab rows (n, V).  Token j is sign-reversed
    iff the closed-form RKL/FKL logits grads disagree there; same algebra as
    probe_logit_conflict.py (aF=ps-pt, aR=ps*(lr+1)-ps*c, c=SUM ps(lr+1)),
    where the closed form was verified against autograd to machine precision.

    2026-12-07 robustness gate (smoke surfaced the need): the raw sign test
    is numerically fragile -- for near-tie tokens (ps~pt) the sign of aF is
    set by bf16 forward noise, so ~20% of probe-selected zero-conflict
    positions "flip" under an equivalent forward.  A conflict token now
    must also be *confidently* signed:
      min(|aR|,|aF|) > minforce_frac * force_top   (meaningful in both grads)
      |aF| > afr_frac * ps                          (sign not noise)
    Calibrated on the 520 zeroconf_760 positions: base flags 4/520 (0.8%);
    at the 600-step checkpoints it still catches 25 (rkl) / 3 (fkl)
    positions, i.e. real creations survive the gate.  Set both to 0 to get
    the legacy unconditioned test.
    """
    with torch.no_grad():
        lr = lps_rows - lpt_rows
        ps = lps_rows.exp()
        pt = lpt_rows.exp()
        c = (ps * (lr + 1)).sum(-1, keepdim=True)
        aF = ps - pt
        aR = ps * (lr + 1) - ps * c
        force = aF.abs() + aR.abs()
        k = min(topk, force.shape[-1])
        top = torch.topk(force, k, dim=-1).indices
        aFt = aF.gather(-1, top)
        aRt = aR.gather(-1, top)
        neg = (aRt * aFt) < 0
        if minforce_frac > 0 or afr_frac > 0:
            ftop = force.gather(-1, top).max(-1, keepdim=True).values
            strong = torch.ones_like(neg)
            if minforce_frac > 0:
                strong &= (torch.minimum(aRt.abs(), aFt.abs())
                           > minforce_frac * ftop)
            if afr_frac > 0:
                pst = ps.gather(-1, top)
                strong &= (aFt.abs() > afr_frac * pst)
            neg &= strong
        return neg


def zc_scan(student, teacher, rows, masks, args):
    """No-grad sweep over all rows; returns (n_active, n_conflict, {(pi,pos)}).
    Position indexing must match the training loop: ids = prompt+response[:s1],
    logits_to_keep=L+1, response positions s0..s1 map to logits[0, :L, :]."""
    conflicted = {}
    n_active = 0
    with torch.no_grad():
        for pi, r in enumerate(rows):
            mask = masks[pi]
            if not mask.any():
                continue
            rr = len(r["response_ids"])
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                sel = [s0 + j for j in range(L) if mask[s0 + j]]
                if not sel:
                    continue
                ids = torch.tensor(
                    [r["prompt_ids"] + r["response_ids"][:s1]],
                    dtype=torch.long, device="cuda")
                lt = teacher(input_ids=ids,
                             logits_to_keep=L + 1).logits[0, :L, :]
                ls = student(input_ids=ids,
                             logits_to_keep=L + 1).logits[0, :L, :]
                idx = torch.tensor([p - s0 for p in sel], device="cuda")
                lpt = torch.log_softmax(lt[idx].float(), dim=-1)
                lps = torch.log_softmax(ls[idx].float(), dim=-1)
                bad = zc_conflict_rows(
                    lps, lpt, args.zc_topk, args.zc_minforce_frac,
                    args.zc_afr_frac).any(-1)
                for p, b in zip(sel, bad.tolist()):
                    if b:
                        conflicted[(pi, p)] = True
                n_active += len(sel)
                del ids, lt, ls
    return n_active, len(conflicted), conflicted


def load_model(path, trainable):
    from transformers import AutoModelForCausalLM

    try:
        m = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="flash_attention_2",
        )
    except (ImportError, ValueError):
        # flash-attn missing (Colab) or GPU unsupported (e.g. T4 sm75)
        m = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa",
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
    ap.add_argument("--positions-npz", default=None)
    ap.add_argument("--flag", default=None)
    ap.add_argument("--all-positions", action="store_true",
                    help="train on every response position (no mask file)")
    ap.add_argument("--loss", choices=["rkl", "fkl", "rkl_fkl", "dynamic_fkl",
                                       "eopd", "teacher_topk_ce", "mixed",
                                       "dyn_mixed"],
                    default="rkl", help="loss at masked/all positions; "
                    "'mixed' uses FKL where --fkl-flag is true and RKL "
                    "elsewhere; 'dyn_mixed' recomputes that split every step "
                    "from the conflict mass of the current forward")
    ap.add_argument("--fkl-flag", default=None,
                    help="--loss mixed: boolean flag in --positions-npz selecting "
                         "the masked positions that use FKL (the rest use RKL)")
    ap.add_argument("--ce-topk", type=int, default=16,
                    help="teacher top-K for teacher_topk_ce (soft labels)")
    ap.add_argument("--dynamic-fkl-teacher-threshold", type=float, default=0.01,
                    help="dynamic_fkl: use FKL iff any teacher token p_T > this "
                         "has student p_S < --dynamic-fkl-student-threshold")
    ap.add_argument("--dynamic-fkl-student-threshold", type=float, default=0.01,
                    help="dynamic_fkl: student threshold for the uncovered test")
    ap.add_argument("--zc-refresh", type=int, default=0,
                    help=">0: dynamic zero-conflict mask -- every N steps "
                    "re-test active masked positions for sign-reversed tokens "
                    "(top-K combined force, closed-form grads) and DROP "
                    "conflicted ones; 0 = static mask (default)")
    ap.add_argument("--zc-topk", type=int, default=64,
                    help="top-K combined-force set size for --zc-refresh")
    ap.add_argument("--zc-minforce-frac", type=float, default=0.05,
                    help="zc refresh: a sign-reversed token counts only if "
                         "min(|aR|,|aF|) > this fraction of force_top "
                         "(0 = legacy raw sign test)")
    ap.add_argument("--zc-afr-frac", type=float, default=0.05,
                    help="zc refresh: ... and |aF| > this fraction of the "
                         "token's ps (filters bf16-noise sign flips on "
                         "near-tie tokens; 0 = legacy)")
    ap.add_argument("--dyn-heavy-mass", type=float, default=0.5,
                    help="dyn_mixed: a position uses FKL iff its conflict mass "
                         "(sum of ps over conflict tokens) exceeds this; "
                         "recomputed every step from the training forward")
    ap.add_argument("--dyn-margin", type=float, default=0.05,
                    help="dyn_mixed: token conflict condition is "
                         "0 < log(ps/pt) < RKL - margin; equivalently "
                         "|aR|/ps > margin.  0 reproduces the 12-05 top-64 "
                         "mass definition almost exactly (corr 1.0)")
    ap.add_argument("--dyn-reverse", action="store_true", default=False,
                    help="dyn_mixed: reversed assignment -- heavy (mass > "
                         "--dyn-heavy-mass) uses RKL, the rest use FKL "
                         "(control arm)")
    ap.add_argument("--eopd-tau", type=float, default=0.8,
                    help="teacher-entropy threshold for the extra FKL term")
    ap.add_argument("--eopd-alpha", type=float, default=1.0,
                    help="weight of the extra FKL term")
    ap.add_argument("--fkl-alpha", type=float, default=1.0,
                    help="rkl_fkl: weight of the FKL term")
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
    ap.add_argument("--save-final", action="store_true", default=True)
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    ap.add_argument("--save-steps", default="",
                    help="comma-separated step numbers to snapshot "
                         "(e.g. 50,100,150); saved as step_%04d dirs")
    args = ap.parse_args()
    if args.loss == "mixed" and args.all_positions:
        raise SystemExit("--loss mixed is only supported with --positions-npz "
                         "--flag/--fkl-flag")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        n = min(len(r["response_ids"]), args.max_response)
        r["response_ids"] = r["response_ids"][:n]

    if args.all_positions:
        masks = [np.ones(len(r["response_ids"]), dtype=bool) for r in rows]
        n_selected = sum(int(m.sum()) for m in masks)
        flag_name = "all_positions"
    else:
        if not args.positions_npz or not args.flag:
            raise SystemExit("--positions-npz and --flag are required "
                             "unless --all-positions is set")
        pz = np.load(args.positions_npz)
        flag = pz[args.flag].astype(bool)
        if args.loss == "mixed":
            if not args.fkl_flag:
                raise SystemExit("--loss mixed requires --fkl-flag")
            fkl_flag_all = pz[args.fkl_flag].astype(bool)
            if int((fkl_flag_all & ~flag).sum()) != 0:
                raise SystemExit(
                    f"--fkl-flag {args.fkl_flag!r} is not a subset of "
                    f"--flag {args.flag!r} "
                    f"({int((fkl_flag_all & ~flag).sum())} positions outside)")
            by_traj_fkl = {}
            for t, p, f in zip(pz["traj"], pz["pos"], fkl_flag_all):
                if f:
                    by_traj_fkl.setdefault(int(t), []).append(int(p))
        by_traj = {}
        for t, p, f in zip(pz["traj"], pz["pos"], flag):
            if f:
                by_traj.setdefault(int(t), []).append(int(p))

        masks, fkl_masks = [], []
        n_selected = 0
        for pi, r in enumerate(rows):
            rr = len(r["response_ids"])
            m = np.zeros(rr, dtype=bool)
            for p in by_traj.get(pi, []):
                if 0 <= p < rr:
                    m[p] = True
            masks.append(m)
            n_selected += int(m.sum())
            if args.loss == "mixed":
                mf = np.zeros(rr, dtype=bool)
                for p in by_traj_fkl.get(pi, []):
                    if 0 <= p < rr:
                        mf[p] = True
                fkl_masks.append(mf)
        flag_name = args.flag
    if n_selected == 0:
        raise SystemExit(f"flag {flag_name!r} selects no positions")
    if args.loss == "mixed":
        n_fkl = sum(int(m.sum()) for m in fkl_masks)
        if n_fkl == 0:
            raise SystemExit(f"--fkl-flag {args.fkl_flag!r} selects no positions")
        if n_fkl >= n_selected:
            raise SystemExit("--loss mixed: fkl flag covers all masked positions")
        log(f"flag={flag_name} positions={n_selected} fkl={n_fkl} "
            f"rkl={n_selected - n_fkl}")
    log(f"flag={flag_name} positions={n_selected} "
        f"trajectories_with_mask={sum(int(m.any()) for m in masks)}/{len(rows)}")

    config = {
        "positions_npz": (None if args.all_positions
                          else str(args.positions_npz)),
        "flag": flag_name,
        "n_selected": n_selected, "steps": args.steps, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed,
        "model_path": args.model_path, "teacher_path": args.teacher_path,
        "max_response": args.max_response, "chunk": args.chunk,
        "segment": args.segment, "loss": args.loss,
        "fkl_flag": (args.fkl_flag if args.loss == "mixed" else None),
        "n_fkl_selected": (sum(int(m.sum()) for m in fkl_masks)
                           if args.loss == "mixed" else 0),
        "eopd_tau": args.eopd_tau if args.loss == "eopd" else None,
        "eopd_alpha": args.eopd_alpha if args.loss == "eopd" else None,
        "fkl_alpha": args.fkl_alpha if args.loss == "rkl_fkl" else None,
        "ce_topk": args.ce_topk if args.loss == "teacher_topk_ce" else None,
        "dynamic_fkl_teacher_threshold": (args.dynamic_fkl_teacher_threshold
                                          if args.loss == "dynamic_fkl" else None),
        "dynamic_fkl_student_threshold": (args.dynamic_fkl_student_threshold
                                          if args.loss == "dynamic_fkl" else None),
        "zc_refresh": (args.zc_refresh if args.zc_refresh > 0 else None),
        "zc_topk": (args.zc_topk if args.zc_refresh > 0 else None),
        "zc_minforce_frac": (args.zc_minforce_frac
                             if args.zc_refresh > 0 else None),
        "zc_afr_frac": (args.zc_afr_frac
                        if args.zc_refresh > 0 else None),
        "dyn_heavy_mass": (args.dyn_heavy_mass
                           if args.loss == "dyn_mixed" else None),
        "dyn_margin": (args.dyn_margin
                       if args.loss == "dyn_mixed" else None),
        "dyn_reverse": (bool(args.dyn_reverse)
                        if args.loss == "dyn_mixed" else None),
        "weights_saved": bool(args.save_final),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(out_dir / "mask.json", "w") as f:
        if args.all_positions:
            json.dump({"all_positions": True,
                       "n_trajectories": len(rows),
                       "n_positions": n_selected}, f)
        else:
            json.dump({str(pi): [int(p) for p in np.where(m)[0]]
                       for pi, m in enumerate(masks)}, f)
    if args.loss == "mixed":
        with open(out_dir / "fkl_mask.json", "w") as f:
            json.dump({"fkl_flag": args.fkl_flag,
                       "n_fkl": sum(int(m.sum()) for m in fkl_masks),
                       "n_total": n_selected,
                       "by_traj": {str(pi): [int(p) for p in np.where(m)[0]]
                                   for pi, m in enumerate(fkl_masks)}}, f)

    log("loading teacher")
    teacher = load_model(args.teacher_path, trainable=False)
    log("loading student")
    student = load_model(args.model_path, trainable=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    zc_hist = None
    if args.zc_refresh > 0:
        zc_hist = out_dir / "mask_history"
        zc_hist.mkdir(parents=True, exist_ok=True)
        n_active, n_conf, _ = zc_scan(student, teacher, rows, masks, args)
        log(f"zc dynamic mask: refresh={args.zc_refresh} topk={args.zc_topk} "
            f"minforce_frac={args.zc_minforce_frac} "
            f"afr_frac={args.zc_afr_frac} "
            f"active={n_active} conflicted_at_base={n_conf}")
        with open(zc_hist / "refresh_log.jsonl", "w") as fz:
            fz.write(json.dumps({"step": 0, "event": "base_scan",
                                 "n_active": n_active,
                                 "n_conflict": n_conf}) + "\n")
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    ptr = 0
    t0 = time.time()
    metrics_path = out_dir / "metrics.jsonl"
    save_at = {int(s) for s in args.save_steps.split(",") if s.strip()}

    with open(metrics_path, "w") as fm:
        for step in range(1, args.steps + 1):
            batch = []
            while len(batch) < args.batch_size:
                if ptr >= len(order):
                    rng.shuffle(order); ptr = 0
                batch.append(order[ptr]); ptr += 1
            total_all = sum(len(rows[i]["response_ids"]) for i in batch)
            total_sel = sum(int(masks[i].sum()) for i in batch)
            opt.zero_grad()
            train_sum = 0.0
            rkl_all_sum = fkl_all_sum = 0.0
            rkl_sel_sum = fkl_sel_sum = 0.0
            n_fkl_sel = 0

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
                        if args.loss in ("rkl", "rkl_fkl", "dynamic_fkl",
                                         "eopd", "mixed", "dyn_mixed"):
                            rkl_pos = (ps * (lps - lpt)).sum(-1)
                        else:
                            with torch.no_grad():
                                rkl_pos = (ps * (lps - lpt)).sum(-1)
                        if args.loss in ("fkl", "rkl_fkl", "dynamic_fkl",
                                         "eopd", "mixed", "dyn_mixed"):
                            fkl_pos = (pt * (lpt - lps)).sum(-1)
                        else:
                            with torch.no_grad():
                                fkl_pos = (pt * (lpt - lps.detach())).sum(-1)
                        if args.loss == "mixed":
                            fk = torch.tensor(
                                fkl_masks[pi][s0 + c0:s0 + c1],
                                dtype=torch.bool, device="cuda")
                        elif args.loss == "dyn_mixed":
                            # 2026-12-08: per-step dynamic FKL mask from the
                            # SAME forward logits, using the exact conflict
                            # inequality (closed form: aF=ps-pt, aR=ps*(lr-RKL),
                            # lr=log(ps/pt), RKL=sum ps*lr):
                            #   token j conflicts  <=>  0 < lr_j < RKL - margin
                            # (lr>0 gives aF>0; RKL-lr>margin keeps aR away
                            # from the sign-noise boundary).  Position mass =
                            # sum of ps over conflicting tokens; heavy (FKL)
                            # iff mass > --dyn-heavy-mass.
                            with torch.no_grad():
                                lrs = (lps - lpt).detach()
                                pss = ps.detach()
                                rkls = (pss * lrs).sum(-1, keepdim=True)
                                neg = (lrs > 0) & (
                                    (rkls - lrs) > args.dyn_margin)
                                mass = (pss * neg.to(pss.dtype)).sum(-1)
                                fk = mass > args.dyn_heavy_mass
                        if args.loss == "rkl":
                            loss_pos = rkl_pos
                        elif args.loss == "fkl":
                            loss_pos = fkl_pos
                        elif args.loss == "rkl_fkl":
                            loss_pos = rkl_pos + args.fkl_alpha * fkl_pos
                        elif args.loss == "teacher_topk_ce":
                            topv, topi = lpt.topk(args.ce_topk, dim=-1)
                            pt_top = topv.exp()
                            pt_top = pt_top / pt_top.sum(
                                -1, keepdim=True).clamp_min(1e-12)
                            loss_pos = -(pt_top * lps.gather(-1, topi)).sum(-1)
                        elif args.loss == "dynamic_fkl":
                            uncovered = ((pt > args.dynamic_fkl_teacher_threshold)
                                         & (ps < args.dynamic_fkl_student_threshold)).any(-1)
                            loss_pos = torch.where(uncovered, fkl_pos, rkl_pos)
                        elif args.loss == "mixed":
                            loss_pos = torch.where(fk, fkl_pos, rkl_pos)
                        elif args.loss == "dyn_mixed":
                            if args.dyn_reverse:
                                loss_pos = torch.where(fk, rkl_pos, fkl_pos)
                            else:
                                loss_pos = torch.where(fk, fkl_pos, rkl_pos)
                        else:  # eopd: RKL + alpha * 1[H_T > tau] * FKL
                            ht = -(pt * lpt).sum(-1)
                            loss_pos = rkl_pos + args.eopd_alpha * fkl_pos * (
                                ht > args.eopd_tau).to(fkl_pos.dtype)
                        m = torch.tensor(
                            mask[s0 + c0:s0 + c1], dtype=torch.bool,
                            device="cuda")
                        if m.any():
                            loss_sum = loss_sum + loss_pos[m].sum()
                            rkl_sel_sum += float(rkl_pos.detach()[m].sum())
                            fkl_sel_sum += float(fkl_pos.detach()[m].sum())
                            if args.loss == "dynamic_fkl":
                                n_fkl_sel += int(uncovered[m].sum())
                            elif args.loss == "mixed":
                                n_fkl_sel += int(fk[m].sum())
                            elif args.loss == "dyn_mixed":
                                fkl_use = (~fk) if args.dyn_reverse else fk
                                n_fkl_sel += int((fkl_use & m).sum())
                        rkl_all_sum += float(rkl_pos.detach().sum())
                        fkl_all_sum += float(fkl_pos.detach().sum())
                        del lpt, lps, ps, pt, rkl_pos, fkl_pos, loss_pos
                    if mask[s0:s1].any():
                        (loss_sum / total_sel).backward()
                    train_sum += float(loss_sum.detach())
                    del ids, lt, ls, loss_sum
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            opt.step()

            rec = {
                "step": step, "flag": args.flag,
                "n_positions_all": int(total_all),
                "n_positions_selected": int(total_sel),
                "mean_train_loss_selected": train_sum / max(total_sel, 1),
                "mean_rkl_selected": rkl_sel_sum / max(total_sel, 1),
                "mean_rkl_all": rkl_all_sum / max(total_all, 1),
                "mean_fkl_selected": fkl_sel_sum / max(total_sel, 1),
                "mean_fkl_all": fkl_all_sum / max(total_all, 1),
                "n_fkl_selected": int(n_fkl_sel),
                "frac_fkl_selected": n_fkl_sel / max(total_sel, 1),
                "elapsed_s": float(time.time() - t0),
            }
            fm.write(json.dumps(rec) + "\n"); fm.flush()
            if args.zc_refresh > 0 and step % args.zc_refresh == 0:
                n_active, n_conf, conflicted = zc_scan(
                    student, teacher, rows, masks, args)
                dropped = 0
                for (pi, p) in conflicted:
                    if masks[pi][p]:
                        masks[pi][p] = False
                        dropped += 1
                n_after = sum(int(m.sum()) for m in masks)
                log(f"zc refresh @step {step}: conflict={n_conf} "
                    f"dropped={dropped} active={n_after}")
                if n_after * 2 < n_active:
                    log(f"WARNING: zc mask shrank below 50% of scanned active "
                        f"({n_after}/{n_active})")
                np.savez(zc_hist / f"step_{step:04d}.npz",
                         traj=np.array([pi for m in masks
                                        for _ in np.where(m)[0]],
                                       dtype=np.int64),
                         pos=np.array([int(p) for m in masks
                                       for p in np.where(m)[0]],
                                      dtype=np.int64))
                with open(zc_hist / "refresh_log.jsonl", "a") as fz:
                    fz.write(json.dumps({
                        "step": step, "event": "refresh",
                        "n_active_scanned": n_active,
                        "n_conflict": n_conf, "n_dropped": dropped,
                        "n_active_after": int(n_after)}) + "\n")
            if step % 5 == 0 or step == 1:
                fklpos = (f"fkl_pos={rec['frac_fkl_selected']*100:.1f}% "
                          if args.loss in ("dynamic_fkl", "mixed",
                                           "dyn_mixed") else "")
                log(f"step {step}/{args.steps} "
                    f"loss_sel={rec['mean_train_loss_selected']:.5f} "
                    f"rkl_sel={rec['mean_rkl_selected']:.5f} "
                    f"rkl_all={rec['mean_rkl_all']:.5f} "
                    f"fkl_sel={rec['mean_fkl_selected']:.5f} "
                    f"{fklpos}"
                    f"elapsed={rec['elapsed_s']:.0f}s")
            if step in save_at:
                from transformers import AutoTokenizer
                ckpt = out_dir / f"step_{step:04d}"
                log(f"saving snapshot to {ckpt}")
                student.save_pretrained(ckpt, safe_serialization=True)
                AutoTokenizer.from_pretrained(
                    args.model_path).save_pretrained(ckpt)

    if args.save_final:
        ckpt = out_dir / f"step_{args.steps:04d}"
        log(f"saving checkpoint to {ckpt}")
        student.save_pretrained(ckpt, safe_serialization=True)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model_path).save_pretrained(ckpt)
    del student, teacher
    gc.collect(); torch.cuda.empty_cache()
    log(f"done; out={out_dir}")


if __name__ == "__main__":
    main()
