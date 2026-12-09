#!/usr/bin/env python
"""Full-vocab per-position entropy for the joint4 entropy-matching check.

The existing joint4 eval files only store ``hs_base`` / ``ht_base`` (base
student/teacher entropy) and per-arm KL scalars.  They do **not** store the
trained arms' entropies, so the question "does FKL training bring the student
entropy close to the teacher entropy at teacher-high-entropy positions?"
needs one extra forward pass per model.

This script computes, for a fixed 64-trajectory set (training pool or heldout
repl64):

  - teacher full-vocab entropy ``ht`` at every response position;
  - ``keep = ht > threshold`` (default 1.0), i.e. teacher-high positions;
  - full-vocab entropy ``hs_<model>`` for every ``--models`` entry, computed
    only at ``keep`` positions (NaN elsewhere, to save compute).

Typical use (GPU machine):

  # training trajectories (pool)
  python -I scripts/analysis/eval_entropy_at_positions.py \
    --positions-npz tasks/balanced_quadrants_20261128/positions.npz \
    --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --selected tasks/balanced_quadrants_20261128/selected_64.json \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             hh_fkl=outputs/bal_joint4_20261129/hh_fkl/train/step_0200 \
             hl_fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
             lh_fkl=outputs/bal_joint4_20261129/lh_fkl/train/step_0200 \
             ll_fkl=outputs/bal_joint4_20261129/ll_fkl/train/step_0200 \
    --teacher-path /root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
    --device cuda --teacher-high-threshold 1.0 \
    --out outputs/bal_joint4_20261129/entropy_matching/pool_entropy.npz

  # heldout repl64
  python -I scripts/analysis/eval_entropy_at_positions.py \
    --positions-npz outputs/bal_joint4_20261129/eval/holdout_position_kl.npz \
    --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
    --selected outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json \
    ... --out outputs/bal_joint4_20261129/entropy_matching/heldout_entropy.npz

The output npz contains ``traj``, ``pos``, ``ht``, ``keep`` and one
``hs_<model>`` array per model.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"


def log(msg: str) -> None:
    print(f"[entropy] {msg}", flush=True)


def load_model(path: str, device: str, threads: int):
    import torch
    from transformers import AutoModelForCausalLM

    p = Path(path).expanduser()
    if p.exists():
        path = str(p.resolve())
    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                path, attn_implementation="flash_attention_2", **kwargs)
        except Exception as exc:
            log(f"flash_attention_2 unavailable ({exc}); using sdpa")
            model = AutoModelForCausalLM.from_pretrained(
                path, attn_implementation="sdpa", **kwargs)
    else:
        torch.set_num_threads(threads)
        kwargs["device_map"] = {"": "cpu"}
        kwargs["attn_implementation"] = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    model.requires_grad_(False)
    return model


def entropy_from_logits(logits, chunk):
    import torch
    out = []
    for c0 in range(0, logits.shape[0], chunk):
        c1 = min(logits.shape[0], c0 + chunk)
        lp = torch.log_softmax(logits[c0:c1].float(), dim=-1)
        p = lp.exp()
        out.append((-(p * lp).sum(-1)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions-npz", default=None,
                    help="reference positions file with traj/pos (optional)")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs (base + FKL arms)")
    ap.add_argument("--teacher-path", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--teacher-high-threshold", type=float, default=1.0,
                    help="compute student entropy only where ht > this")
    ap.add_argument("--compute-all", action="store_true",
                    help="compute student entropy at every position")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]
    lengths = np.array([len(r["response_ids"]) for r in rows], dtype=np.int64)
    coff = np.concatenate([[0], np.cumsum(lengths)])
    traj = np.repeat(np.arange(len(rows), dtype=np.int64), lengths)
    pos = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
    N = len(traj)

    if args.positions_npz:
        pz = np.load(args.positions_npz)
        if not np.array_equal(pz["traj"].astype(np.int64), traj) or \
           not np.array_equal(pz["pos"].astype(np.int64), pos):
            raise SystemExit(
                "positions npz is not aligned with selected rows / lengths")
    log(f"rows={len(rows)} positions={N} "
        f"teacher_high_threshold={args.teacher_high_threshold}")
    if args.dry_run:
        return

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA requested but torch.cuda.is_available() is False; "
            "use --device cpu or run on a GPU machine")

    specs = [s.split("=", 1) for s in args.models]
    names = [n for n, _ in specs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate --models names")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "data": str(Path(args.data).resolve()),
        "selected": str(Path(args.selected).resolve()),
        "teacher_path": str(Path(args.teacher_path).expanduser().resolve()),
        "models": {n: str(Path(p).expanduser().resolve()) for n, p in specs},
        "n_positions": int(N),
        "teacher_high_threshold": float(args.teacher_high_threshold),
        "compute_all": bool(args.compute_all),
        "n_teacher_high": None,
        "elapsed_sec": {},
    }

    t0 = time.time()
    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device, args.threads)
    ht = np.full(N, np.nan, dtype=np.float32)
    with torch.inference_mode():
        for ti, row in enumerate(rows):
            lo = int(coff[ti])
            rr = len(row["response_ids"])
            prompt = row["prompt_ids"]
            resp = row["response_ids"]
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long,
                                   device=args.device)
                logits = teacher(input_ids=ids,
                                 logits_to_keep=L + 1).logits[0, :L, :]
                ht[lo + s0:lo + s1] = entropy_from_logits(logits, args.chunk)
                del logits, ids
            if ti % 4 == 0:
                log(f"  teacher traj {ti}/{len(rows)} "
                    f"elapsed={time.time() - t0:.0f}s")
    summary["elapsed_sec"]["teacher"] = float(time.time() - t0)
    del teacher
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()

    if args.compute_all:
        keep = np.ones(N, dtype=bool)
    else:
        keep = ht > args.teacher_high_threshold
    summary["n_teacher_high"] = int(keep.sum())
    log(f"teacher-high positions: {int(keep.sum())} / {N}")

    arrays = {"traj": traj.astype(np.int32), "pos": pos.astype(np.int32),
              "ht": ht, "keep": keep}
    for name, path in specs:
        log(f"loading {name}: {path}")
        model = load_model(path, args.device, args.threads)
        hs = np.full(N, np.nan, dtype=np.float32)
        t1 = time.time()
        with torch.inference_mode():
            for ti, row in enumerate(rows):
                lo = int(coff[ti])
                rr = len(row["response_ids"])
                if not keep[lo:lo + rr].any():
                    continue
                prompt = row["prompt_ids"]
                resp = row["response_ids"]
                for s0 in range(0, rr, args.segment):
                    s1 = min(rr, s0 + args.segment)
                    L = s1 - s0
                    if not keep[lo + s0:lo + s1].any():
                        continue
                    ids = torch.tensor([prompt + resp[:s1]],
                                       dtype=torch.long, device=args.device)
                    logits = model(input_ids=ids,
                                   logits_to_keep=L + 1).logits[0, :L, :]
                    ent = entropy_from_logits(logits, args.chunk)
                    dst = slice(lo + s0, lo + s1)
                    hs[dst] = np.where(keep[dst], ent, np.nan)
                    del logits, ids
                if ti % 8 == 0:
                    log(f"  {name} traj {ti}/{len(rows)} "
                        f"elapsed={time.time() - t1:.0f}s")
        arrays[f"hs_{name}"] = hs
        summary["elapsed_sec"][name] = float(time.time() - t1)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    np.savez_compressed(out, **arrays)
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"wrote {out} and {summary_path}")


if __name__ == "__main__":
    main()
