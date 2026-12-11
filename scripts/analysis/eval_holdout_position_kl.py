#!/usr/bin/env python
"""Per-position RKL/FKL on the 64 held-out repl trajectories.

Unlike ``eval_holdout_kl.py`` which only writes the aggregate mean, this
script saves one row per response position:

  traj, pos,
  rkl_<model>, fkl_<model>        for every --models entry,
  hs_base, ht_base,               full-vocab entropies of the base student /
  ps1_base, pt1_base,             top-1 probabilities,
  ps_at_t1_base, pt_at_s1_base,  cross top-1 probabilities,
  top1match_base

so a downstream script can group positions by base RKL, entropy quadrants,
per-trajectory behaviour, etc.

Example (CPU, while the GPU is busy):
  python -I scripts/analysis/eval_holdout_position_kl.py \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             arm=outputs/stu_low_tea_high_rkl_lr3e6_20261127/train/step_0200 \
    --device cpu --threads 12 \
    --out outputs/heldout_positions/stu_low_rkl.npz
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
            "selected_repl_64.json")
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
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-traj", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[i] for i in selected]
    if args.max_traj:
        rows = rows[:args.max_traj]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]
    log(f"held-out trajectories: {len(rows)}")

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

    trajs = []
    poss = []
    model_vals = {name: {"rkl": [], "fkl": [], "hs": []} for name in names}
    base_feats = {k: [] for k in
                  ("ht", "ps1", "pt1", "ps_at_t1", "pt_at_s1",
                   "top1match")}

    t0 = time.time()
    with torch.inference_mode():
        for ti, row in enumerate(rows):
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
                        rkl = (ps * (lps - lpt)).sum(-1).float().cpu().numpy()
                        fkl = (pt * (lpt - lps)).sum(-1).float().cpu().numpy()
                        # student entropy per model (teacher entropy is
                        # model-independent on fixed trajectories -> base only)
                        hs = -(ps * lps).sum(-1).float().cpu().numpy()
                        model_vals[name]["rkl"].append(rkl)
                        model_vals[name]["fkl"].append(fkl)
                        model_vals[name]["hs"].append(hs)
                        if name == args.base_name:
                            ht = -(pt * lpt).sum(-1).float().cpu().numpy()
                            ps1 = ps.max(-1).values.float().cpu().numpy()
                            pt1 = pt.max(-1).values.float().cpu().numpy()
                            s1i = ps.argmax(-1, keepdim=True)
                            t1i = pt.argmax(-1, keepdim=True)
                            ps_at_t1 = torch.gather(ps, 1, t1i).squeeze(1)
                            pt_at_s1 = torch.gather(pt, 1, s1i).squeeze(1)
                            base_feats["ht"].append(ht)
                            base_feats["ps1"].append(ps1)
                            base_feats["pt1"].append(pt1)
                            base_feats["ps_at_t1"].append(
                                ps_at_t1.float().cpu().numpy())
                            base_feats["pt_at_s1"].append(
                                pt_at_s1.float().cpu().numpy())
                            base_feats["top1match"].append(
                                (s1i == t1i).squeeze(1).cpu().numpy())
                        del lpt, lps, ps, pt, rkl, fkl
                    del ls
                trajs.append(np.full(L, ti, dtype=np.int32))
                poss.append(np.arange(s0, s1, dtype=np.int32))
                del lt, ids
            if ti % 2 == 0:
                log(f"  traj {ti + 1}/{len(rows)} elapsed={time.time() - t0:.0f}s")

    traj = np.concatenate(trajs)
    pos = np.concatenate(poss)
    arrays = {"traj": traj, "pos": pos}
    for name in names:
        arrays[f"rkl_{name}"] = np.concatenate(model_vals[name]["rkl"])
        arrays[f"fkl_{name}"] = np.concatenate(model_vals[name]["fkl"])
        arrays[f"hs_{name}"] = np.concatenate(model_vals[name]["hs"])
    for k, v in base_feats.items():
        arrays[f"{k}_base"] = np.concatenate(v)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    summary = {
        "data": str(args.data),
        "selected": str(args.selected),
        "n_traj": len(rows),
        "n_positions": int(len(traj)),
        "models": {},
        "elapsed_s": time.time() - t0,
    }
    for name in names:
        summary["models"][name] = {
            "path": dict(specs)[name],
            "rkl": float(arrays[f"rkl_{name}"].mean()),
            "fkl": float(arrays[f"fkl_{name}"].mean()),
        }
    base = summary["models"][args.base_name]
    for name in names:
        rec = summary["models"][name]
        rec["rkl_reduction"] = (base["rkl"] - rec["rkl"]) / base["rkl"]
        rec["fkl_reduction"] = (base["fkl"] - rec["fkl"]) / base["fkl"]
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
