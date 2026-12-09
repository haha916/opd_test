#!/usr/bin/env python
"""Full-vocabulary entropy groups at a given student checkpoint.

For every position of the 64 fixed trajectories (same order as
``flatten_positions_64traj.npz``), compute with full-vocabulary softmax:

    H_S = -sum_v p_S(v) log p_S(v)
    H_T = -sum_v p_T(v) log p_T(v)
    RKL = sum_v p_S(v) log(p_S(v)/p_T(v))

for both the base student and an arbitrary checkpoint.  Positions are split
at each model by H_S > H_T (student flatter than teacher) vs H_S < H_T
(student sharper than teacher), mirroring the ``entropy_gt`` / ``entropy_dyn``
pilot arms.

Outputs ``entropy_groups.npz`` (per-position arrays) and ``stats.json``
(counts, RKL sums/shares, transition matrix, quantiles).
"""

from __future__ import annotations

import argparse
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


def group_stats(hs, ht, rkl, mask, base_hs, base_rkl):
    """Stats for one group (mask over positions)."""
    d = hs[mask] - ht[mask]
    out = {
        "n": int(mask.sum()),
        "frac": float(mask.mean()),
        "mean_h_s": float(hs[mask].mean()),
        "mean_h_t": float(ht[mask].mean()),
        "mean_dh": float(d.mean()),
        "median_dh": float(np.median(d)),
        "dh_q05": float(np.quantile(d, 0.05)),
        "dh_q95": float(np.quantile(d, 0.95)),
        "mean_rkl": float(rkl[mask].mean()),
        "median_rkl": float(np.median(rkl[mask])),
        "rkl_sum": float(rkl[mask].sum()),
        "mean_base_h_s": float(base_hs[mask].mean()),
        "mean_base_rkl": float(base_rkl[mask].mean()),
        "mean_d_rkl": float((rkl[mask] - base_rkl[mask]).mean()),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--flat", default=str(FLAT))
    ap.add_argument("--model-path", required=True,
                    help="checkpoint student to analyze")
    ap.add_argument("--base-path", default=BASE)
    ap.add_argument("--teacher-path", default=TEACHER)
    ap.add_argument("--out-dir",
                    default=str(REPO_ROOT / "outputs/allrkl_ckpt_20261114/"
                                "entropy_groups_step200"))
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--segment", type=int, default=2048)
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
    hs0 = np.zeros(n, dtype=np.float32)
    ht = np.zeros(n, dtype=np.float32)
    hs1 = np.zeros(n, dtype=np.float32)
    rkl0 = np.zeros(n, dtype=np.float32)
    rkl1 = np.zeros(n, dtype=np.float32)
    log(f"positions={n} trajectories={len(rows)}")

    log("loading teacher")
    teacher = load_model(args.teacher_path)
    log("loading base student")
    base = load_model(args.base_path)
    log(f"loading checkpoint student: {args.model_path}")
    stu = load_model(args.model_path)

    # The flat file groups rows into contiguous per-trajectory blocks, but the
    # blocks are NOT in selected-list order (the order comes from the dict in
    # collect_rkl_flatten_positions.py).  Build the block layout explicitly.
    starts = [0] + [i for i in range(1, n) if traj[i] != traj[i - 1]] + [n]
    blocks = [(int(traj[s]), s, starts[k + 1])
              for k, s in enumerate(starts[:-1])]
    assert len(blocks) == len(rows), (len(blocks), len(rows))
    assert sorted(t for t, _, _ in blocks) == list(range(len(rows)))
    for t, a, b in blocks:
        assert pos[a:b].tolist() == list(range(b - a)), t
        assert len(rows[t]["response_ids"]) == b - a, t

    t0 = time.time()
    with torch.inference_mode():
        for bi, (t, a, b) in enumerate(blocks):
            r = rows[t]
            rr = b - a
            for s0 in range(0, rr, args.segment):
                s1 = min(rr, s0 + args.segment)
                L = s1 - s0
                ids = torch.tensor(
                    [r["prompt_ids"] + r["response_ids"][:s1]],
                    dtype=torch.long, device="cuda")
                lt = teacher(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                lb = base(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                ls = stu(input_ids=ids, logits_to_keep=L + 1).logits[0, :L, :]
                for c0 in range(0, L, args.chunk):
                    c1 = min(L, c0 + args.chunk)
                    o = a + s0 + c0
                    e = a + s0 + c1
                    lpt = torch.log_softmax(lt[c0:c1].float(), dim=-1)
                    lpb = torch.log_softmax(lb[c0:c1].float(), dim=-1)
                    lps = torch.log_softmax(ls[c0:c1].float(), dim=-1)
                    pt = lpt.exp()
                    ht[o:e] = (-(pt * lpt).sum(-1)).cpu().numpy()
                    hs0[o:e] = (-(lpb.exp() * lpb).sum(-1)).cpu().numpy()
                    hs1[o:e] = (-(lps.exp() * lps).sum(-1)).cpu().numpy()
                    rkl0[o:e] = (
                        (lpb.exp() * (lpb - lpt)).sum(-1)).cpu().numpy()
                    rkl1[o:e] = (
                        (lps.exp() * (lps - lpt)).sum(-1)).cpu().numpy()
                del ids, lt, lb, ls
            if bi % 8 == 7 or bi == len(blocks) - 1:
                log(f"traj block {bi+1}/{len(blocks)} (traj={t}) "
                    f"elapsed={time.time()-t0:.0f}s")

    del stu, base, teacher
    torch.cuda.empty_cache()

    g0_gt = hs0 > ht
    g1_gt = hs1 > ht
    g0_lt = ~g0_gt
    g1_lt = ~g1_gt
    eps = 1e-12

    stats = {
        "model_path": args.model_path,
        "base_path": args.base_path,
        "n_positions": int(n),
        "overall": {
            "base_mean_h_s": float(hs0.mean()),
            "ckpt_mean_h_s": float(hs1.mean()),
            "mean_h_t": float(ht.mean()),
            "base_mean_dh": float((hs0 - ht).mean()),
            "ckpt_mean_dh": float((hs1 - ht).mean()),
            "base_frac_hs_gt_ht": float(g0_gt.mean()),
            "ckpt_frac_hs_gt_ht": float(g1_gt.mean()),
            "base_mean_rkl": float(rkl0.mean()),
            "ckpt_mean_rkl": float(rkl1.mean()),
        },
        "groups_at_base": {
            "hs_gt_ht": group_stats(hs0, ht, rkl0, g0_gt, hs0, rkl0),
            "hs_lt_ht": group_stats(hs0, ht, rkl0, g0_lt, hs0, rkl0),
        },
        "groups_at_ckpt": {},
        "transition_base_to_ckpt": {
            "gt_to_gt": int((g0_gt & g1_gt).sum()),
            "gt_to_lt": int((g0_gt & g1_lt).sum()),
            "lt_to_gt": int((g0_lt & g1_gt).sum()),
            "lt_to_lt": int((g0_lt & g1_lt).sum()),
        },
        "rkl_share_at_ckpt": {
            "hs_gt_ht": float(rkl1[g1_gt].sum() / max(rkl1.sum(), eps)),
            "hs_lt_ht": float(rkl1[g1_lt].sum() / max(rkl1.sum(), eps)),
        },
        "rkl_share_at_base": {
            "hs_gt_ht": float(rkl0[g0_gt].sum() / max(rkl0.sum(), eps)),
            "hs_lt_ht": float(rkl0[g0_lt].sum() / max(rkl0.sum(), eps)),
        },
    }
    for name, mask in [("hs_gt_ht", g1_gt), ("hs_lt_ht", g1_lt)]:
        stats["groups_at_ckpt"][name] = group_stats(
            hs1, ht, rkl1, mask, hs0, rkl0)

    # transition-conditioned RKL: how much each base->ckpt cell carries now
    for name, mask in [
            ("base_gt_ckpt_gt", g0_gt & g1_gt),
            ("base_gt_ckpt_lt", g0_gt & g1_lt),
            ("base_lt_ckpt_gt", g0_lt & g1_gt),
            ("base_lt_ckpt_lt", g0_lt & g1_lt)]:
        stats.setdefault("transition_cells", {})[name] = {
            "n": int(mask.sum()),
            "mean_rkl_ckpt": float(rkl1[mask].mean()),
            "mean_base_rkl": float(rkl0[mask].mean()),
            "mean_d_rkl": float((rkl1[mask] - rkl0[mask]).mean()),
            "rkl_share_ckpt": float(rkl1[mask].sum() / max(rkl1.sum(), eps)),
        }

    np.savez_compressed(
        out_dir / "entropy_groups.npz",
        traj=traj, pos=pos,
        h_s_base=hs0, h_t=ht, h_s_ckpt=hs1,
        rkl_base=rkl0, rkl_ckpt=rkl1,
        hs_gt_ht_base=g0_gt, hs_gt_ht_ckpt=g1_gt,
    )
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    o = stats["overall"]
    print("\n=== overall ===")
    print(f"base  H_S={o['base_mean_h_s']:.4f}  H_T={o['mean_h_t']:.4f}  "
          f"DH={o['base_mean_dh']:+.4f}  P(H_S>H_T)={o['base_frac_hs_gt_ht']:.3f}")
    print(f"ckpt  H_S={o['ckpt_mean_h_s']:.4f}  H_T={o['mean_h_t']:.4f}  "
          f"DH={o['ckpt_mean_dh']:+.4f}  P(H_S>H_T)={o['ckpt_frac_hs_gt_ht']:.3f}")
    print(f"RKL   base={o['base_mean_rkl']:.5f}  ckpt={o['ckpt_mean_rkl']:.5f}")
    for where in ("groups_at_base", "groups_at_ckpt"):
        print(f"\n=== {where} ===")
        for name in ("hs_gt_ht", "hs_lt_ht"):
            g = stats[where][name]
            print(f"{name}: n={g['n']} ({g['frac']*100:.1f}%)  "
                  f"H_S={g['mean_h_s']:.4f} H_T={g['mean_h_t']:.4f} "
                  f"DH={g['mean_dh']:+.4f}  RKL={g['mean_rkl']:.5f} "
                  f"(base {g['mean_base_rkl']:.5f}, d={g['mean_d_rkl']:+.5f})")
    print("\n=== transition base -> ckpt ===")
    print(stats["transition_base_to_ckpt"])
    print("\n=== rkl share at ckpt ===")
    print(stats["rkl_share_at_ckpt"])
    print("\n=== transition cells ===")
    for k, v in stats["transition_cells"].items():
        print(f"{k}: n={v['n']} RKL={v['mean_rkl_ckpt']:.5f} "
              f"(base {v['mean_base_rkl']:.5f}, d={v['mean_d_rkl']:+.5f}) "
              f"share={v['rkl_share_ckpt']*100:.1f}%")
    log("saved " + str(out_dir / "stats.json"))


if __name__ == "__main__":
    main()
