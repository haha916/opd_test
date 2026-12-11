#!/usr/bin/env python
"""Exact full-vocab RKL/FKL on teacher-generated benchmark trajectories.

Data: ``scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl``
(teacher-generated aime24/aime25/amc23, n=4 per question).  Each row has
``prompt_ids`` and ``response_ids``; the trajectories are fixed and never used
in the fixed-pool training.

For every checkpoint and every response position:
  RKL = sum_v p_S(v) [log p_S(v) - log p_T(v)]
  FKL = sum_v p_T(v) [log p_T(v) - log p_S(v)]
over the full vocabulary.  Results are reported overall and per benchmark,
with reductions relative to the base student.

Example:
  python -I scripts/analysis/eval_teacher_eval_kl.py \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             rkl=outputs/bb3600_rkl_lr3e6_20261126/train/step_0200 \
             fkl=outputs/bb3600_fkl_lr3e6_20261126/train/step_0200 \
    --device cuda --max-response 16384 \
    --out outputs/bb3600_compare_20261126/eval/teacher_eval_kl.json
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
DATA_GLOB = str(REPO / "scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl")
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


def load_rows(pattern, max_response, max_traj=0):
    paths = sorted(Path(p) for p in glob.glob(pattern))
    if not paths:
        paths = [Path(pattern)]
    rows = []
    for p in paths:
        bench = p.stem
        for line in open(p):
            r = json.loads(line)
            r["_bench"] = r.get("bench", bench)
            r["response_ids"] = r["response_ids"][:max_response]
            if r["response_ids"]:
                rows.append(r)
            if max_traj and len(rows) >= max_traj:
                return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-glob", default=DATA_GLOB)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs, e.g. base=/path/to/model")
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--max-response", type=int, default=16384)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-traj", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    rows = load_rows(args.data_glob, args.max_response, args.max_traj)
    benches = sorted({r["_bench"] for r in rows})
    n_pos = sum(len(r["response_ids"]) for r in rows)
    log(f"rows={len(rows)} positions={n_pos} benches={benches}")

    specs = [spec.split("=", 1) for spec in args.models]
    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    students = {}
    for name, path in specs:
        log(f"loading {name}: {path}")
        students[name] = load_model(path, args.device)

    keys = ["rkl", "fkl"]
    acc = {
        name: {b: {k: 0.0 for k in keys} | {"n": 0} for b in benches}
        for name in students
    }
    t0 = time.time()
    with torch.inference_mode():
        for ri, row in enumerate(rows):
            bench = row["_bench"]
            prompt = row["prompt_ids"]
            resp = row["response_ids"]
            rr = len(resp)
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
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
                        rkl = (ps * (lps - lpt)).sum(-1)
                        fkl = (pt * (lpt - lps)).sum(-1)
                        acc[name][bench]["rkl"] += float(rkl.sum())
                        acc[name][bench]["fkl"] += float(fkl.sum())
                        acc[name][bench]["n"] += int(rkl.numel())
                        del lpt, lps, ps, pt, rkl, fkl
                    del ls
                del lt, ids
            if ri % 20 == 0:
                log(f"  traj {ri + 1}/{len(rows)} elapsed={time.time() - t0:.0f}s")

    def summarize(group):
        n = sum(d["n"] for d in group.values())
        out = {k: sum(d[k] for d in group.values()) / max(n, 1) for k in keys}
        out["n_positions"] = int(n)
        return out

    base = acc[args.base_name]
    base_all = summarize(base)
    out = {
        "data": {
            "glob": str(args.data_glob),
            "n_rows": len(rows),
            "n_positions": int(n_pos),
            "benches": benches,
            "max_response": args.max_response,
            "note": "teacher-generated benchmark trajectories; fixed, not in training",
        },
        "heldout": "teacher_eval",
        "models": {},
    }
    for name, group in acc.items():
        by_bench = {}
        for b in benches:
            d = group[b]
            rec = {k: d[k] / max(d["n"], 1) for k in keys}
            rec["n_positions"] = int(d["n"])
            if base[b]["n"] > 0:
                for k in keys:
                    rec[f"{k}_reduction"] = (base[b][k] / base[b]["n"] - rec[k]) / (
                        base[b][k] / base[b]["n"])
            by_bench[b] = rec
        overall = summarize(group)
        rec = {"by_bench": by_bench, **overall}
        for k in keys:
            rec[f"{k}_reduction"] = (base_all[k] - overall[k]) / base_all[k]
        rec["path"] = dict(specs)[name]
        out["models"][name] = rec
    out["elapsed_s"] = time.time() - t0
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        log(f"saved {args.out}")

    del students, teacher
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
