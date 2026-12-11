#!/usr/bin/env python
"""Measure how likely each model is to reach a stored panel prefix.

For a state with prefix ``prompt + response[:pos]``, the reach probability of
that state under model m is

    P_m(state) = prod_{t < pos} p_m(response[t] | prompt + response[:t])

We report log P, log P / pos (per-token), the geometric-mean token probability,
and the minimum token probability.  The per-token number is the comparable one
across states of different lengths.

This is the diagnostic for the prefix-selection question: if FKL/RKL reach the
base-rollout prefixes much less often than base does, those prefixes are not
on-policy states for the trained models.

Example:
  python -I scripts/analysis/analyze_prefix_reach.py \
    --states .../panel_fixed/states.jsonl \
    --reference .../rollouts/base_ref \
    --models base=/content/models/Qwen3-1.7B \
             fkl=.../fixedfkl60/train/step_0060 \
             rkl=.../fixedrkl60/train/step_0060 \
             teacher=/content/models/Qwen3-4B-Instruct-2507 \
    --tokenizer-path /content/models/Qwen3-1.7B \
    --out-dir .../prefix_reach
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exploration_common as C  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--states", required=True)
    p.add_argument("--reference", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True, help="name=path ...")
    p.add_argument("--tokenizer-path", default="")
    p.add_argument("--max-states", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=0,
                   help="skip states whose prefix exceeds this many tokens")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def load_reference(paths):
    refs = {}
    for spec in paths:
        p = Path(spec)
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            for r in C.read_jsonl(f):
                refs[(r.get("bench"), int(r.get("index", 0)), int(r.get("sample", 0)))] = r
    return refs


def dtype_from_name(name):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16,
            "float32": torch.float32}[name]


def load_model(path, device, dtype):
    from transformers import AutoModelForCausalLM
    kwargs = dict(torch_dtype=dtype, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        try:
            import flash_attn  # noqa: F401
            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:
            pass
    else:
        kwargs["device_map"] = "cpu"
    return AutoModelForCausalLM.from_pretrained(path, **kwargs)


def prefix_logprobs(model, ids, prompt_len, pos, device):
    """Return per-token log-probs for response[:pos] under model."""
    import torch
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    n = int(ids_t.shape[1])
    # We need logits at positions prompt_len-1 .. prompt_len+pos-2.  Keeping the
    # last pos+1 logits gives exactly prompt_len-1 .. n-1, so take the first pos.
    try:
        out = model(input_ids=ids_t, logits_to_keep=pos + 1)
        logits = out.logits[:, :pos, :]
    except TypeError:
        out = model(input_ids=ids_t)
        logits = out.logits[:, prompt_len - 1:prompt_len + pos - 1, :]
    if logits.shape[1] != pos:
        logits = out.logits[:, prompt_len - 1:prompt_len + pos - 1, :]
    targets = ids_t[:, prompt_len:prompt_len + pos]
    logp = torch.log_softmax(logits.float(), dim=-1)
    vals = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
    return vals.detach().float().cpu().numpy()


def main():
    args = parse_args()
    if not args.tokenizer_path:
        args.tokenizer_path = args.models[0].split("=", 1)[1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    states = C.read_jsonl(args.states)
    if args.max_states:
        states = states[:args.max_states]
    refs = load_reference(args.reference)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)

    rows = []
    for st in states:
        key = (st["bench"], int(st["index"]), int(st["sample"]))
        ref = refs.get(key)
        if ref is None:
            C.log(f"skip state {st.get('state_id')}: no reference for {key}")
            continue
        prompt = [int(t) for t in ref["prompt_ids"]]
        pos = int(st["pos"])
        resp = [int(t) for t in ref["response_ids"][:pos]]
        ids = prompt + resp
        if args.max_tokens and len(ids) > args.max_tokens:
            C.log(f"skip state {st.get('state_id')}: prefix {len(ids)} > {args.max_tokens}")
            continue
        rows.append({
            "state_id": int(st["state_id"]),
            "group": st.get("group"),
            "bench": st["bench"], "index": int(st["index"]),
            "sample": int(st["sample"]), "pos": pos,
            "prompt_len": len(prompt), "prefix_len": len(ids),
            "p_T": st.get("p_T"), "p_base": st.get("p_base"),
            "p_fkl": st.get("p_fkl"), "p_rkl": st.get("p_rkl"),
            "ids": ids,
        })

    results = {r["state_id"]: {k: r[k] for k in
               ("state_id", "group", "bench", "index", "sample", "pos",
                "prompt_len", "prefix_len", "p_T", "p_base", "p_fkl", "p_rkl")}
               for r in rows}
    dtype = dtype_from_name(args.dtype)
    for spec in args.models:
        name, path = spec.split("=", 1)
        if not Path(path).exists():
            C.log(f"skip model {name}: {path} not found")
            continue
        C.log(f"loading {name}: {path}")
        t0 = time.time()
        model = load_model(path, args.device, dtype)
        model.eval()
        C.log(f"loaded {name} in {time.time()-t0:.1f}s")
        for r in rows:
            if r["pos"] <= 0:
                vals = np.asarray([], dtype=float)
            else:
                vals = prefix_logprobs(model, r["ids"], r["prompt_len"],
                                       r["pos"], args.device)
            n = len(vals)
            rec = results[r["state_id"]]
            rec[f"{name}_logp"] = float(vals.sum()) if n else 0.0
            rec[f"{name}_logp_per_token"] = float(vals.mean()) if n else None
            rec[f"{name}_geomean_prob"] = (
                float(np.exp(vals.mean())) if n else 1.0)
            rec[f"{name}_min_token_logp"] = float(vals.min()) if n else None
            rec[f"{name}_n_tokens"] = n
            C.log(f"{name} state {r['state_id']} pos={r['pos']} "
                  f"logp/token={rec[f'{name}_logp_per_token']}")
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    out = list(results.values())
    C.write_jsonl_atomic(out_dir / "prefix_reach.jsonl", out)

    # summary over states that have every model's per-token value
    names = [s.split("=", 1)[0] for s in args.models]
    names = [n for n in names if any(f"{n}_logp_per_token" in r for r in out)]
    lines = ["# Prefix reach probabilities", "",
             f"- states: {len(out)}", f"- models: {', '.join(names)}", ""]
    if names:
        lines += ["| model | n | mean logP/token | median logP/token | mean geomean prob |",
                  "|---|---:|---:|---:|---:|"]
        for n in names:
            vals = [r[f"{n}_logp_per_token"] for r in out
                    if r.get(f"{n}_logp_per_token") is not None]
            if not vals:
                continue
            lines.append(f"| {n} | {len(vals)} | {np.mean(vals):+.3f} | "
                         f"{np.median(vals):+.3f} | {np.mean(np.exp(vals)):.4f} |")
        base = "base"
        if base in names:
            lines += ["", "## Difference from base (per-token logP)", "",
                      "| model | mean Δ | median Δ | n |", "|---|---:|---:|---:|"]
            for n in names:
                if n == base:
                    continue
                ds = [r[f"{n}_logp_per_token"] - r[f"{base}_logp_per_token"]
                      for r in out
                      if r.get(f"{n}_logp_per_token") is not None
                      and r.get(f"{base}_logp_per_token") is not None]
                if ds:
                    lines.append(f"| {n} | {np.mean(ds):+.3f} | {np.median(ds):+.3f} | {len(ds)} |")
        # per-state worst model
        lines += ["", "## Per-state worst model (per-token logP)", "",
                  "| state | group | pos | worst model | worst logP/token | base |",
                  "|---:|---|---:|---|---:|---:|"]
        for r in out:
            vals = {n: r.get(f"{n}_logp_per_token") for n in names}
            vals = {n: v for n, v in vals.items() if v is not None}
            if not vals:
                continue
            worst = min(vals, key=vals.get)
            lines.append(f"| {r['state_id']} | {r.get('group')} | {r['pos']} | "
                         f"{worst} | {vals[worst]:+.3f} | "
                         f"{r.get('base_logp_per_token', float('nan')):+.3f} |")
    (out_dir / "PREFIX_REACH.md").write_text("\n".join(lines), encoding="utf-8")
    C.write_json_atomic(out_dir / "summary.json", {
        "states": len(out), "models": names,
        "settings": vars(args),
    })
    C.log(f"wrote {out_dir}/PREFIX_REACH.md")


if __name__ == "__main__":
    main()
