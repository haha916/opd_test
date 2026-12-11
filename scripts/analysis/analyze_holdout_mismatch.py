#!/usr/bin/env python
"""Occurrence rates of the two extreme mismatches on held-out trajectories.

For every held-out response position and each student checkpoint:
  * student-high/teacher-low: student top1 pS>0.5 and teacher pT at that
    token < 0.01 (also pS>0.3 / pT<0.01).
  * teacher-high/student-low: teacher top1 pT>0.5 (or >0.3) and student pS
    at that token < 0.01.
  * uncovered position: any teacher token pT>0.05 with pS<0.01.
  * uncovered token count: number of tokens with pT>0.05 and pS<0.01.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SELECTED = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json"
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
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[i] for i in selected]
    log(f"held-out trajectories: {len(rows)}")

    specs = [spec.split("=", 1) for spec in args.models]
    log("loading teacher")
    teacher = load_model(args.teacher_path, args.device)
    students = {}
    for name, path in specs:
        log(f"loading {name}: {path}")
        students[name] = load_model(path, args.device)

    keys = ["excess_05", "excess_03", "teacher_05", "teacher_03",
            "uncovered_pos", "uncovered_tok"]
    acc = {name: {k: 0.0 for k in keys} for name in students}
    n = 0
    t0 = time.time()
    with torch.inference_mode():
        for ti, row in enumerate(rows):
            prompt = row["prompt_ids"]
            resp = row["response_ids"][:args.max_response]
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
                        pt = lpt.exp()
                        ps = lps.exp()
                        t1 = pt.argmax(-1)
                        s1i = ps.argmax(-1)
                        pt1 = pt.max(-1).values
                        ps1 = ps.max(-1).values
                        pt_at_s = pt.gather(1, s1i[:, None]).squeeze(1)
                        ps_at_t = ps.gather(1, t1[:, None]).squeeze(1)
                        acc[name]["excess_05"] += float(
                            ((ps1 > 0.5) & (pt_at_s < 0.01)).sum())
                        acc[name]["excess_03"] += float(
                            ((ps1 > 0.3) & (pt_at_s < 0.01)).sum())
                        acc[name]["teacher_05"] += float(
                            ((pt1 > 0.5) & (ps_at_t < 0.01)).sum())
                        acc[name]["teacher_03"] += float(
                            ((pt1 > 0.3) & (ps_at_t < 0.01)).sum())
                        unc = (pt > 0.05) & (ps < 0.01)
                        acc[name]["uncovered_pos"] += float(unc.any(-1).sum())
                        acc[name]["uncovered_tok"] += float(unc.sum())
                        del lpt, lps, pt, ps, t1, s1i, pt1, ps1, pt_at_s, ps_at_t, unc
                    del ls
                del lt, ids
            n += rr
            if ti % 4 == 0:
                log(f"  traj {ti + 1}/{len(rows)} n={n} elapsed={time.time() - t0:.0f}s")

    base = acc[args.base_name]
    out = {"heldout": {"selected": str(args.selected), "n_traj": len(rows),
                       "n_positions": n}, "models": {}}
    for name, a in acc.items():
        rec = {k: a[k] / max(n, 1) for k in keys}
        rec["counts"] = {k: int(a[k]) for k in keys}
        rec["path"] = dict(specs)[name]
        for k in keys:
            if base[k] > 0:
                rec[f"{k}_rel_base"] = a[k] / base[k] - 1.0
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
