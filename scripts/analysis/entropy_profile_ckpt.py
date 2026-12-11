#!/usr/bin/env python
"""Per-position teacher/student entropy for one checkpoint (memory-light).

Loads the teacher, base student, and checkpoint student ONE AT A TIME and
stores only per-position entropy scalars, so it can run while another job
occupies most of the GPU.  Order matches ``flatten_positions_64traj.npz``.

Outputs entropy_profile.npz with traj, pos, h_t, hs_base, hs_ckpt and prints
the base-side / ckpt-side group statistics:

  * positions with H_S < H_T at base  (entropy_dyn's initial selection)
  * positions with H_S >= H_T at base (the "other side")
  * same split at the checkpoint
  * base-side -> ckpt-side transition matrix
  * "other side at both endpoints" subset (never selected at either endpoint)

Usage:
  python scripts/analysis/entropy_profile_ckpt.py \
    --model-path outputs/entropy_arms_200_20261114/entropy_dyn/step_0200 \
    --out-dir outputs/entropy_arms_200_20261114/entropy_dyn/entropy_profile_step200
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO_ROOT / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"
FLAT = REPO_ROOT / "outputs/long_run_20261112/rkl/flatten_positions_64traj.npz"
BASE = "/root/autodl-tmp/models/models/Qwen3-1.7B"
TEACHER = "/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(path):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    m.eval()
    m.requires_grad_(False)
    return m


def compute_entropy(path, rows, blocks, n, segment, chunk):
    log(f"loading {path}")
    model = load_model(path)
    out = np.zeros(n, dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for bi, (t, a, b) in enumerate(blocks):
            r = rows[t]
            rr = b - a
            for s0 in range(0, rr, segment):
                s1 = min(rr, s0 + segment)
                L = s1 - s0
                ids = torch.tensor(
                    [r["prompt_ids"] + r["response_ids"][:s1]],
                    dtype=torch.long, device="cuda")
                lg = model(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                for c0 in range(0, L, chunk):
                    c1 = min(L, c0 + chunk)
                    lp = torch.log_softmax(lg[c0:c1].float(), dim=-1)
                    out[a + s0 + c0:a + s0 + c1] = (
                        -(lp.exp() * lp).sum(-1)).cpu().numpy()
                del ids, lg
            if bi % 16 == 15 or bi == len(blocks) - 1:
                log(f"  block {bi+1}/{len(blocks)} elapsed={time.time()-t0:.0f}s")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def group(name, hs, base, ht, mask):
    d = hs[mask] - base[mask]
    return {
        "name": name, "n": int(mask.sum()),
        "mean_hs_base": float(base[mask].mean()),
        "mean_hs_ckpt": float(hs[mask].mean()),
        "mean_ht": float(ht[mask].mean()),
        "mean_dhs": float(d.mean()),
        "median_dhs": float(np.median(d)),
        "frac_up": float((d > 0).mean()),
        "frac_up_0.01": float((d > 0.01).mean()),
        "frac_down_0.01": float((d < -0.01).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--flat", default=str(FLAT))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--base-path", default=BASE)
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--skip-teacher", action="store_true",
                    help="reuse h_t from --out-dir/entropy_profile.npz")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]

    flat = np.load(args.flat)
    traj = flat["traj"].astype(np.int32)
    pos = flat["pos"].astype(np.int32)
    n = len(traj)
    starts = [0] + [i for i in range(1, n) if traj[i] != traj[i - 1]] + [n]
    blocks = [(int(traj[s]), s, starts[k + 1]) for k, s in enumerate(starts[:-1])]
    assert len(blocks) == len(rows)
    for t, a, b in blocks:
        assert pos[a:b].tolist() == list(range(b - a)), t
        assert len(rows[t]["response_ids"]) == b - a, t
    log(f"positions={n} trajectories={len(rows)} ckpt={args.model_path}")

    prev = out_dir / "entropy_profile.npz"
    if args.skip_teacher and prev.exists():
        ht = np.load(prev)["h_t"]
        log("reusing h_t")
    else:
        ht = compute_entropy(args.teacher_path, rows, blocks, n,
                             args.segment, args.chunk)
    hs0 = compute_entropy(args.base_path, rows, blocks, n,
                          args.segment, args.chunk)
    hs1 = compute_entropy(args.model_path, rows, blocks, n,
                          args.segment, args.chunk)

    np.savez_compressed(out_dir / "entropy_profile.npz",
                        traj=traj, pos=pos, h_t=ht, hs_base=hs0, hs_ckpt=hs1)

    b_lt = hs0 < ht
    b_ge = ~b_lt
    c_lt = hs1 < ht
    c_ge = ~c_lt
    stats = {
        "model_path": args.model_path,
        "overall": {
            "base_mean_hs": float(hs0.mean()), "ckpt_mean_hs": float(hs1.mean()),
            "mean_ht": float(ht.mean()),
            "base_frac_lt": float(b_lt.mean()), "ckpt_frac_lt": float(c_lt.mean()),
        },
        "groups_dhs": [
            group("base H_S<H_T (initial trained side)", hs1, hs0, ht, b_lt),
            group("base H_S>=H_T (initial other side)", hs1, hs0, ht, b_ge),
            group("ckpt H_S<H_T (final trained side)", hs1, hs0, ht, c_lt),
            group("ckpt H_S>=H_T (final other side)", hs1, hs0, ht, c_ge),
            group("base>=H_T & ckpt>=H_T (never at endpoints)", hs1, hs0, ht, b_ge & c_ge),
            group("base<H_T & ckpt>=H_T (left the mask)", hs1, hs0, ht, b_lt & c_ge),
            group("base>=H_T & ckpt<H_T (entered the mask)", hs1, hs0, ht, b_ge & c_lt),
            group("base<H_T & ckpt<H_T (stayed trained)", hs1, hs0, ht, b_lt & c_lt),
        ],
        "transition": {
            "lt_to_lt": int((b_lt & c_lt).sum()),
            "lt_to_ge": int((b_lt & c_ge).sum()),
            "ge_to_lt": int((b_ge & c_lt).sum()),
            "ge_to_ge": int((b_ge & c_ge).sum()),
        },
    }
    with open(out_dir / "entropy_profile_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
