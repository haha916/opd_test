#!/usr/bin/env python
"""Per-position RKL/FKL on the fixed 64-trajectory training pool.

The training pool is exactly the one used by
``train_fixed_pool_position_mask_loss.py``: the 64 trajectories in
``selected_64.json``, responses truncated to ``--max-response`` (7168).
Every response position is evaluated with full-vocabulary RKL and FKL:

  RKL = sum_v p_S(v) [log p_S(v) - log p_T(v)]
  FKL = sum_v p_T(v) [log p_T(v) - log p_S(v)]

Results are stored as one float32 array per model and metric, aligned to the
``traj``/``pos`` rows of ``--positions-npz``.  This lets a downstream script
group positions arbitrarily (selected / high-set unselected / outside, RKL
bands, entropy bands, ...).

Example:
  python -I scripts/analysis/eval_pool_position_kl.py \
    --positions-npz outputs/shape_arms_20261116/positions_bb3600.npz \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             full=outputs/highbb_full_rkl_lr3e6_20261127/train/step_0200 \
             part=outputs/bb3600_rkl_lr3e6_20261126/train/step_0200 \
    --device cuda \
    --out outputs/highbb_full_vs_partial_20261127/eval/pool_position_kl.npz
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SELECTED = (REPO / "outputs/multiquery_fixed_20261109/state_diversity/"
            "selected_64.json")
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SELECTED))
    ap.add_argument("--positions-npz", required=True,
                    help="mask file whose traj/pos rows define the output order")
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs, e.g. base=/path/to/model")
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--out", required=True,
                    help="output .npz path; a .summary.json is written next "
                         "to it")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    pz = np.load(args.positions_npz)
    traj = pz["traj"].astype(np.int64)
    pos = pz["pos"].astype(np.int64)
    n_positions = len(traj)

    # (traj, pos) -> row index in the positions npz.
    idx_map = np.full((len(rows), args.max_response), -1, dtype=np.int64)
    traj_max = int(traj.max()) if n_positions else -1
    pos_max = int(pos.max()) if n_positions else -1
    if traj_max >= len(rows):
        raise SystemExit(f"positions npz traj max {traj_max} exceeds "
                         f"{len(rows)} selected rows")
    if pos_max >= args.max_response:
        raise SystemExit(f"positions npz pos max {pos_max} exceeds "
                         f"--max-response {args.max_response}")
    idx_map[traj, pos] = np.arange(n_positions, dtype=np.int64)
    mapped = idx_map[traj, pos]
    if not np.array_equal(mapped, np.arange(n_positions)):
        raise SystemExit("positions npz has duplicate (traj,pos) rows")

    total_pool = sum(len(r["response_ids"]) for r in rows)
    log(f"rows={len(rows)} positions_npz={n_positions} "
        f"pool_positions={total_pool}")

    specs = [spec.split("=", 1) for spec in args.models]
    names = [name for name, _ in specs]
    if args.base_name not in names:
        raise SystemExit(f"--base-name {args.base_name!r} not in --models")

    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    students = {}
    for name, path in specs:
        log(f"loading {name}: {path}")
        students[name] = load_model(path, args.device)

    rkl = {name: np.full(n_positions, np.nan, dtype=np.float32)
           for name in names}
    fkl = {name: np.full(n_positions, np.nan, dtype=np.float32)
           for name in names}
    seen = {name: np.zeros(n_positions, dtype=bool) for name in names}

    t0 = time.time()
    with torch.inference_mode():
        for ti, row in enumerate(rows):
            prompt = row["prompt_ids"]
            resp = row["response_ids"]
            rr = len(resp)
            if rr == 0 or (idx_map[ti, :rr] < 0).all():
                continue
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                if (idx_map[ti, s0:s1] < 0).all():
                    continue
                L = s1 - s0
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long,
                                   device=args.device)
                lt = teacher(input_ids=ids, logits_to_keep=L + 1
                             ).logits[0, :L, :]
                for name, student in students.items():
                    ls = student(input_ids=ids, logits_to_keep=L + 1
                                 ).logits[0, :L, :]
                    for c0 in range(0, L, args.chunk):
                        c1 = min(L, c0 + args.chunk)
                        lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                        lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                        ps = lps.exp()
                        pt = lpt.exp()
                        rkl_pos = (ps * (lps - lpt)).sum(-1).float()
                        fkl_pos = (pt * (lpt - lps)).sum(-1).float()
                        rkl_np = rkl_pos.cpu().numpy()
                        fkl_np = fkl_pos.cpu().numpy()
                        idxs = idx_map[ti, s0 + c0:s0 + c1]
                        valid = idxs >= 0
                        idxs = idxs[valid]
                        rkl[name][idxs] = rkl_np[valid]
                        fkl[name][idxs] = fkl_np[valid]
                        seen[name][idxs] = True
                        del lpt, lps, ps, pt, rkl_pos, fkl_pos, rkl_np, fkl_np
                    del ls
                del lt, ids
            if ti % 4 == 0:
                log(f"  traj {ti + 1}/{len(rows)} elapsed={time.time() - t0:.0f}s")

    for name in names:
        n_missing = int((~seen[name]).sum())
        if n_missing:
            raise SystemExit(f"{name}: {n_missing} positions not evaluated")
    for name in names:
        if not np.isfinite(rkl[name]).all() or not np.isfinite(fkl[name]).all():
            raise SystemExit(f"{name}: non-finite RKL/FKL values")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"traj": traj.astype(np.int32), "pos": pos.astype(np.int32)}
    for name in names:
        arrays[f"rkl_{name}"] = rkl[name]
        arrays[f"fkl_{name}"] = fkl[name]
    np.savez_compressed(out, **arrays)

    base_rkl = float(rkl[args.base_name].mean())
    base_fkl = float(fkl[args.base_name].mean())

    def rel_reduction(base, value):
        return (base - value) / base if base else float("nan")

    summary = {
        "positions_npz": str(args.positions_npz),
        "data": str(args.data),
        "selected": str(args.selected),
        "n_positions": n_positions,
        "pool_positions": total_pool,
        "models": {},
        "elapsed_s": time.time() - t0,
    }
    for name in names:
        rec = {
            "path": dict(specs)[name],
            "rkl": float(rkl[name].mean()),
            "fkl": float(fkl[name].mean()),
            "rkl_reduction": rel_reduction(base_rkl,
                                           float(rkl[name].mean())),
            "fkl_reduction": rel_reduction(base_fkl,
                                           float(fkl[name].mean())),
        }
        summary["models"][name] = rec
    out_summary = out.with_suffix(".summary.json")
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"saved {out} and {out_summary}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    del students, teacher
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
