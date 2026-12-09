#!/usr/bin/env python
"""Per-position RKL/FKL/entropy on the benchmark-problem held-out pool.

Like ``eval_holdout_position_kl.py`` but for the eval-benchmark held-out set
(``heldout_bench_20261209``), and it stores every model's OWN student entropy
(not just base) so downstream analysis can measure per-quadrant entropy
impact:

  traj, pos, ht                    teacher full-vocab entropy (once)
  rkl_<m>, fkl_<m>, hs_<m>         for every --models entry

Example:
  python -I scripts/analysis/eval_holdout_bench_position.py \
    --out outputs/heldout_bench_20261209/eval/positions.npz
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
DATA = REPO / "outputs/heldout_bench_20261209/teacher_logp.jsonl"
SELECTED = REPO / "outputs/heldout_bench_20261209/heldout_selected_64.json"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(path, device):
    from transformers import AutoModelForCausalLM

    p = Path(path).expanduser()
    if p.exists():
        path = str(p.resolve())
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map={"": 0}, attn_implementation="flash_attention_2",
    ).eval()
    model.requires_grad_(False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SELECTED))
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs; include base=... for quadrants")
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--max-traj", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sel = json.load(open(args.selected))
    rows_all = [json.loads(line) for line in open(args.data)]
    rows = [rows_all[i] for i in sel]
    if args.max_traj > 0:
        rows = rows[:args.max_traj]
    specs = [spec.split("=", 1) for spec in args.models]
    names = [n for n, _ in specs]
    log(f"trajectories: {len(rows)}; models: {names}")

    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    students = {n: load_model(p, args.device) for n, p in specs}

    n_tot = sum(min(len(r["response_ids"]), args.max_response) for r in rows)
    log(f"total positions: {n_tot}")
    out = {"traj": np.zeros(n_tot, np.int32), "pos": np.zeros(n_tot, np.int32),
           "ht": np.zeros(n_tot, np.float32)}
    for n in names:
        out[f"rkl_{n}"] = np.zeros(n_tot, np.float32)
        out[f"fkl_{n}"] = np.zeros(n_tot, np.float32)
        out[f"hs_{n}"] = np.zeros(n_tot, np.float32)

    w = 0
    t0 = time.time()
    with torch.inference_mode():
        for ti, row in enumerate(rows):
            prompt, resp = row["prompt_ids"], row["response_ids"][:args.max_response]
            rr = len(resp)
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long,
                                   device=args.device)
                lt = teacher(input_ids=ids, logits_to_keep=L + 1
                             ).logits[0, :L, :]
                lss = {name: student(input_ids=ids, logits_to_keep=L + 1
                                     ).logits[0, :L, :]
                       for name, student in students.items()}
                out["traj"][w:w + L] = ti
                out["pos"][w:w + L] = np.arange(s0, s1)
                ht_seg = torch.zeros(L, device=args.device)
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                    pt = lpt.exp()
                    ht_seg[c0:c1] = -(pt * lpt).sum(-1)
                    for name, ls in lss.items():
                        lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                        ps = lps.exp()
                        out[f"rkl_{name}"][w + c0:w + c1] = (
                            ps * (lps - lpt)).sum(-1).cpu()
                        out[f"fkl_{name}"][w + c0:w + c1] = (
                            pt * (lpt - lps)).sum(-1).cpu()
                        out[f"hs_{name}"][w + c0:w + c1] = (
                            -(ps * lps).sum(-1)).cpu()
                        del lps, ps
                    del lpt, pt
                out["ht"][w:w + L] = ht_seg.cpu()
                w += L
                del lt, lss, ids, ht_seg
            if ti % 8 == 0:
                log(f"  traj {ti + 1}/{len(rows)} pos {w} "
                    f"elapsed={time.time() - t0:.0f}s")
    assert w == n_tot
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    log(f"saved {args.out} ({time.time() - t0:.0f}s)")
    del students, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
