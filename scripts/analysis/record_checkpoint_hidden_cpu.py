#!/usr/bin/env python
"""Record the student's final hidden state (lm_head input) at selected
positions, on CPU.  Used to compare the context representation of stuck and
twin positions.

Usage:
  python -I scripts/analysis/record_checkpoint_hidden_cpu.py \
    --checkpoint outputs/stuck_twin_20261116/merged_k1/step_0200 \
    --positions-npz outputs/stuck_twin_20261116/positions.npz \
    --flag merged --out-dir outputs/stuck_twin_20261116/checkpoint_hidden
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--flag", default="merged")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    all_rows = [json.loads(line) for line in open(args.data)]
    rows = [all_rows[g] for g in json.load(open(args.selected))]
    pz = np.load(args.positions_npz)
    flag = pz[args.flag].astype(bool)
    sel_rows = np.where(flag)[0]
    n_sel = len(sel_rows)

    from transformers import AutoModelForCausalLM
    log("loading student on CPU")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cpu"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval()
    dim = model.config.hidden_size
    hidden = np.zeros((n_sel, dim), dtype=np.float16)
    sel_map = {int(r): i for i, r in enumerate(sel_rows)}

    buf = {}

    def hook(module, inputs):
        buf["h"] = inputs[0].detach()

    h = model.lm_head.register_forward_pre_hook(hook)
    t0 = time.time()
    lens = np.array([len(r["response_ids"]) for r in rows], dtype=int)
    coff = np.concatenate([[0], np.cumsum(lens)])
    with torch.inference_mode():
        for ti, r in enumerate(rows):
            rr = len(r["response_ids"])
            lo = int(coff[ti])
            if not flag[lo:lo + rr].any():
                continue
            prompt = r["prompt_ids"]
            resp = r["response_ids"]
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                if not flag[lo + s0:lo + s1].any():
                    continue
                ids = torch.tensor([prompt + resp[:s1]], dtype=torch.long)
                model(input_ids=ids, logits_to_keep=L + 1)
                hh = buf["h"][0, :L, :]
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    cs = lo + s0 + c0
                    ce = lo + s0 + c1
                    local = np.where(flag[cs:ce])[0]
                    if len(local) == 0:
                        continue
                    dst = np.array([sel_map[int(x)] for x in (cs + local)])
                    hidden[dst] = hh[c0:c1][torch.from_numpy(local)].float().numpy()
                del ids, hh
            log(f"traj {ti:2d}: elapsed={time.time() - t0:.0f}s")
    h.remove()
    np.savez_compressed(out / "checkpoint_hidden.npz",
                        hidden=hidden, row=sel_rows.astype(np.int64))
    log(f"done; wrote {out}/checkpoint_hidden.npz in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
