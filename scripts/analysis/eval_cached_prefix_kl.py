#!/usr/bin/env python
"""Evaluate student checkpoints on frozen prefixes with a cached teacher.

The teacher top-K cache is produced by ``cache_teacher_topk.py``; this script
only runs the student.  RKL/FKL use the top-K union estimator with a uniform
tail floor (same convention as ``opd_kl_diagnose.topk_pair_metrics``).

Per-position arrays are saved so downstream analysis can bootstrap by
question cluster.

Example:
  python -I scripts/analysis/eval_cached_prefix_kl.py \
    --prefix-jsonl work/prefixes/train_prefix.jsonl \
    --teacher-cache work/prefixes/train_prefix_teacher_top128.npz \
    --models A=work/branches/A/step_0050 B=work/branches/B/step_0048 \
    --out work/results/endpoint_train_prefix.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from branch_refresh_common import (  # noqa: E402
    eval_prefix_cached,
    load_rows,
    load_teacher_cache,
    log,
)


def load_model(path, device):
    from transformers import AutoModelForCausalLM

    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        kwargs["attn_implementation"] = "flash_attention_2"
    else:
        kwargs["device_map"] = {"": "cpu"}
        kwargs["attn_implementation"] = "sdpa"
    m = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
    m.requires_grad_(False)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-jsonl", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-dir-positions", default="",
                    help="optional dir for per-position npz files")
    args = ap.parse_args()

    rows = load_rows(args.prefix_jsonl)
    cache = load_teacher_cache(args.teacher_cache)
    log(f"prefix rows={len(rows)} positions={int(cache['offsets'][-1])} "
        f"topk={cache['topk']}")
    specs = [s.split("=", 1) for s in args.models]
    out_dir_pos = Path(args.out_dir_positions) if args.out_dir_positions else None
    if out_dir_pos:
        out_dir_pos.mkdir(parents=True, exist_ok=True)

    result = {"prefix_jsonl": args.prefix_jsonl,
              "teacher_cache": args.teacher_cache, "models": {}}
    for name, path in specs:
        log(f"loading {name}: {path}")
        model = load_model(path, args.device)
        t0 = time.time()
        res = eval_prefix_cached(model, rows, cache, chunk=args.chunk,
                                 segment=args.segment, device=args.device,
                                 collect_positions=True)
        pos_path = None
        if out_dir_pos:
            pos_path = out_dir_pos / f"{name}.npz"
            np.savez_compressed(
                pos_path,
                rkl=res["rkl"], fkl=res["fkl"],
                offsets=res["offsets"], lengths=res["lengths"],
            )
        rec = {
            "rkl": res["rkl_mean"],
            "fkl": res["fkl_mean"],
            "n_positions": res["n_positions"],
            "path": path,
            "positions_npz": str(pos_path) if pos_path else None,
            "elapsed_s": time.time() - t0,
        }
        result["models"][name] = rec
        log(f"{name}: rkl={rec['rkl']:.6f} fkl={rec['fkl']:.6f} "
            f"n={rec['n_positions']} ({rec['elapsed_s']:.0f}s)")
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    log(f"saved {out}")


if __name__ == "__main__":
    main()
