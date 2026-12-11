#!/usr/bin/env python
"""Per-position RKL/FKL on teacher-generated benchmark trajectories.

Data: ``scripts/colab/teacher_prefix_20261124/rollouts/teacher/*.jsonl``
(aime24/aime25/amc23).  Saves one row per response position:

  row, pos, bench_id,
  rkl_<model>, fkl_<model>,
  hs_base, ht_base, ps1_base, pt1_base, top1match_base

so ``analyze_holdout_position.py`` (or a bench-aware variant) can test
whether improvements concentrate in positions that look like the training
mask (H_S<1, H_T>1, RKL>0.2).

Example (CPU, while the GPU is busy):
  python -I scripts/analysis/eval_teacher_position_kl.py \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             arm=outputs/stu_low_tea_high_rkl_lr3e6_20261127/train/step_0200 \
    --device cpu --threads 12 \
    --out outputs/heldout_positions/teacher_stu_low_rkl.npz
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from pathlib import Path

import numpy as np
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


def load_rows(pattern, max_response, max_rows_per_bench):
    paths = sorted(Path(p) for p in glob.glob(pattern))
    if not paths:
        paths = [Path(pattern)]
    rows = []
    for p in paths:
        bench = p.stem
        bench_rows = []
        for line in open(p):
            r = json.loads(line)
            r["_bench"] = r.get("bench", bench)
            r["response_ids"] = r["response_ids"][:max_response]
            if r["response_ids"]:
                bench_rows.append(r)
        if max_rows_per_bench:
            bench_rows = bench_rows[:max_rows_per_bench]
        rows.extend(bench_rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-glob", default=DATA_GLOB)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-response", type=int, default=16384)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-rows-per-bench", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    rows = load_rows(args.data_glob, args.max_response,
                     args.max_rows_per_bench)
    benches = sorted({r["_bench"] for r in rows})
    bench_id = {b: i for i, b in enumerate(benches)}
    log(f"rows={len(rows)} benches={benches} "
        f"positions={sum(len(r['response_ids']) for r in rows)}")

    specs = [spec.split("=", 1) for spec in args.models]
    names = [n for n, _ in specs]
    if args.base_name not in names:
        raise SystemExit(f"--base-name {args.base_name!r} not in --models")
    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    students = {}
    for name, path in specs:
        log(f"loading {name}: {path}")
        students[name] = load_model(path, args.device)

    row_ids, poss, bids = [], [], []
    model_vals = {name: {"rkl": [], "fkl": []} for name in names}
    base_feats = {k: [] for k in ("hs", "ht", "ps1", "pt1", "top1match")}

    t0 = time.time()
    with torch.inference_mode():
        for ri, row in enumerate(rows):
            prompt = row["prompt_ids"]
            resp = row["response_ids"]
            rr = len(resp)
            bid = bench_id[row["_bench"]]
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
                        rkl = (ps * (lps - lpt)).sum(-1).float().cpu().numpy()
                        fkl = (pt * (lpt - lps)).sum(-1).float().cpu().numpy()
                        model_vals[name]["rkl"].append(rkl)
                        model_vals[name]["fkl"].append(fkl)
                        if name == args.base_name:
                            hs = -(ps * lps).sum(-1).float().cpu().numpy()
                            ht = -(pt * lpt).sum(-1).float().cpu().numpy()
                            ps1 = ps.max(-1).values.float().cpu().numpy()
                            pt1 = pt.max(-1).values.float().cpu().numpy()
                            s1i = ps.argmax(-1, keepdim=True)
                            t1i = pt.argmax(-1, keepdim=True)
                            base_feats["hs"].append(hs)
                            base_feats["ht"].append(ht)
                            base_feats["ps1"].append(ps1)
                            base_feats["pt1"].append(pt1)
                            base_feats["top1match"].append(
                                (s1i == t1i).squeeze(1).cpu().numpy())
                        del lpt, lps, ps, pt, rkl, fkl
                    del ls
                row_ids.append(np.full(L, ri, dtype=np.int32))
                poss.append(np.arange(s0, s1, dtype=np.int32))
                bids.append(np.full(L, bid, dtype=np.uint8))
                del lt, ids
            if ri % 10 == 0:
                log(f"  row {ri + 1}/{len(rows)} elapsed={time.time() - t0:.0f}s")

    arrays = {
        "row": np.concatenate(row_ids),
        "pos": np.concatenate(poss),
        "bench_id": np.concatenate(bids),
    }
    for name in names:
        arrays[f"rkl_{name}"] = np.concatenate(model_vals[name]["rkl"])
        arrays[f"fkl_{name}"] = np.concatenate(model_vals[name]["fkl"])
    for k, v in base_feats.items():
        arrays[f"{k}_base"] = np.concatenate(v)
    arrays["benches"] = np.array(benches)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    summary = {
        "data_glob": str(args.data_glob),
        "n_rows": len(rows),
        "n_positions": int(len(arrays["row"])),
        "benches": benches,
        "models": {},
        "elapsed_s": time.time() - t0,
    }
    for name in names:
        rec = {"path": dict(specs)[name]}
        for b, bid in bench_id.items():
            m = arrays["bench_id"] == bid
            rec[b] = {
                "rkl": float(arrays[f"rkl_{name}"][m].mean()),
                "fkl": float(arrays[f"fkl_{name}"][m].mean()),
            }
        m = np.ones(len(arrays["row"]), dtype=bool)
        rec["rkl"] = float(arrays[f"rkl_{name}"].mean())
        rec["fkl"] = float(arrays[f"fkl_{name}"].mean())
        summary["models"][name] = rec
    base = summary["models"][args.base_name]
    for name in names:
        rec = summary["models"][name]
        rec["rkl_reduction"] = (base["rkl"] - rec["rkl"]) / base["rkl"]
        rec["fkl_reduction"] = (base["fkl"] - rec["fkl"]) / base["fkl"]
        for b in benches:
            rec[b]["rkl_reduction"] = (
                base[b]["rkl"] - rec[b]["rkl"]) / base[b]["rkl"]
            rec[b]["fkl_reduction"] = (
                base[b]["fkl"] - rec[b]["fkl"]) / base[b]["fkl"]
    with open(out.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log(f"saved {out} and {out.with_suffix('.summary.json')}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    del students, teacher
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
