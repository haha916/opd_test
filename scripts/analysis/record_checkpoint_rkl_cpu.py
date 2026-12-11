#!/usr/bin/env python
"""Per-position RKL of one checkpoint, computed on CPU.

The teacher is fixed, so we reuse the teacher log-probs recorded at step 1 on
the same union of student/teacher top-60 token ids.  Only the student
checkpoint is loaded; for each position we gather the student logits on the
recorded union and compute RKL (renormalised over the union).  This avoids
loading the 4B teacher and can run while the GPU is busy.

Usage:
  python -I scripts/analysis/record_checkpoint_rkl_cpu.py \
    --checkpoint outputs/stuck_twin_20261116/merged_k1/step_0200 \
    --positions-npz outputs/stuck_twin_20261116/positions.npz \
    --flag merged --out-dir outputs/stuck_twin_20261116/checkpoint_rkl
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
UNION = REPO / "outputs/long_run_20261112/rkl/step_0001.npz"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--flag", default="merged")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--union-npz", default=str(UNION))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-traj", type=int, default=64)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]

    d = dict(np.load(args.union_npz, allow_pickle=False))
    u_ids = d["u_ids"]
    t_lp = d["u_t_logp"].astype(np.float32)
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    tlens = np.zeros(64, dtype=int)
    tlens[tr] = lens
    coff = np.concatenate([[0], np.cumsum(tlens)])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n) for n in lens])
    idx = coff[rt] + rp
    N, K = u_ids.shape
    U = np.empty((N, K), dtype=np.int32)
    T = np.empty((N, K), dtype=np.float32)
    U[idx] = u_ids
    T[idx] = t_lp

    pz = np.load(args.positions_npz)
    flag = pz[args.flag].astype(bool)
    p_traj = pz["traj"].astype(np.int64)
    p_pos = pz["pos"].astype(np.int64)
    sel_rows = np.where(flag)[0]
    log(f"selected positions={len(sel_rows)}")

    from transformers import AutoModelForCausalLM
    log("loading student on CPU")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cpu"},
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval()

    rkl = np.full(N, np.nan, dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for ti in range(min(args.max_traj, len(rows))):
            r = rows[ti]
            rr = len(r["response_ids"])
            lo = int(coff[ti])
            # skip trajectories with no selected positions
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
                logits = model(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    cs = lo + s0 + c0
                    ce = lo + s0 + c1
                    local = np.where(flag[cs:ce])[0]
                    if len(local) == 0:
                        continue
                    uu = torch.from_numpy(U[cs + local]).long()
                    tt = torch.from_numpy(T[cs + local])
                    lg = logits[c0:c1][torch.from_numpy(local)].float()
                    valid = uu >= 0
                    gathered = torch.gather(
                        lg, 1, uu.clamp_min(0)).masked_fill(~valid, -float("inf"))
                    lz_s = torch.logsumexp(gathered, dim=1)
                    lz_t = torch.logsumexp(
                        torch.where(valid, tt, torch.tensor(-float("inf"))), dim=1)
                    lp = gathered - lz_s[:, None]
                    lq = torch.where(valid, tt, torch.tensor(-float("inf"))) \
                        - lz_t[:, None]
                    val = torch.where(valid, torch.exp(lp) * (lp - lq),
                                      torch.zeros_like(lp)).sum(1)
                    rkl[cs + local] = val.numpy()
                del logits, ids
            log(f"traj {ti:2d}: {ti + 1}/{min(args.max_traj, len(rows))} "
                f"elapsed={time.time() - t0:.0f}s")

    np.savez_compressed(out / "checkpoint_rkl.npz",
                        rkl=rkl, flag=flag, traj=p_traj, pos=p_pos)
    m = flag & np.isfinite(rkl)
    summary = {
        "checkpoint": args.checkpoint,
        "flag": args.flag,
        "n_selected": int(flag.sum()),
        "n_computed": int(m.sum()),
        "rkl_mean": float(rkl[m].mean()),
        "rkl_median": float(np.median(rkl[m])),
        "elapsed_s": float(time.time() - t0),
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
