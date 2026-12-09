#!/usr/bin/env python
"""Record per-position token log-probs for the joint4 loss-direction analysis.

For a selected flag (e.g. ``bal_joint4_HL``, the same 760 positions for the
HL-RKL and HL-FKL arms), this script records for every model in ``--models``:

  - full-vocab log-softmax restricted to the step-1 student/teacher top-60
    union ids (``u_logp_<name>``);
  - full-vocab logZ (``lz_<name>``), so union log-probs can be converted to
    full-vocab probabilities;
  - full-vocab top-k ids and log-probs (``top_ids_<name>``, ``top_lp_<name>``).

The output is one compact npz.  Typical use is to record base, teacher,
HL-RKL and HL-FKL on ``bal_joint4_HL`` and then compare the token-level mass
changes of the two loss directions on identical positions.

GPU example (recommended):

  /root/miniconda3/envs/verl_opd/bin/python -I \
    scripts/analysis/record_joint4_token_logp.py \
    --positions-npz tasks/joint4_paired_20261129/positions.npz \
    --flag bal_joint4_HL \
    --union-npz outputs/long_run_20261112/rkl/step_0001.npz \
    --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
             teacher=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
             rkl=outputs/bal_joint4_20261129/hl_rkl/train/step_0200 \
             fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
    --device cuda \
    --out outputs/bal_joint4_20261129/token_logp/token_logp_hl.npz

CPU is supported with ``--device cpu --threads N`` but is much slower.

The positions file must be aligned with the union npz (same selected 64
trajectories and response lengths).  The script checks this and fails loudly
instead of silently mis-indexing.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SEL = REPO / "tasks/balanced_quadrants_20261128/selected_64.json"
UNION = REPO / "outputs/long_run_20261112/rkl/step_0001.npz"


def log(msg: str) -> None:
    print(f"[token-logp] {msg}", flush=True)


def load_model(path: str, device: str, threads: int):
    import torch
    from transformers import AutoModelForCausalLM

    p = Path(path).expanduser()
    if p.exists():
        path = str(p.resolve())
    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                path, attn_implementation="flash_attention_2", **kwargs)
        except Exception as exc:  # flash-attn may be missing
            log(f"flash_attention_2 unavailable ({exc}); using sdpa")
            model = AutoModelForCausalLM.from_pretrained(
                path, attn_implementation="sdpa", **kwargs)
    else:
        torch.set_num_threads(threads)
        kwargs["device_map"] = {"": "cpu"}
        kwargs["attn_implementation"] = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    model.requires_grad_(False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions-npz", required=True)
    ap.add_argument("--flag", required=True)
    ap.add_argument("--union-npz", default=str(UNION))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SEL))
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path pairs, e.g. base=... rkl=...")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--max-response", type=int, default=7168)
    ap.add_argument("--segment", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--max-positions", type=int, default=0,
                    help="debug: only the first N selected positions")
    ap.add_argument("--dry-run", action="store_true",
                    help="only check positions/union alignment and selection")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    specs = [s.split("=", 1) for s in args.models]
    names = [n for n, _ in specs]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate --models names")

    all_rows = [json.loads(line) for line in open(args.data)]
    selected = json.load(open(args.selected))
    rows = [all_rows[g] for g in selected]
    for r in rows:
        r["response_ids"] = r["response_ids"][:args.max_response]
    lengths = np.array([len(r["response_ids"]) for r in rows], dtype=np.int64)

    d = dict(np.load(args.union_npz, allow_pickle=False))
    u_ids = d["u_ids"]
    tr = d["traj_indices_all"]
    lens = np.diff(d["offsets_all"])
    tlens = np.zeros(len(rows), dtype=np.int64)
    tlens[tr] = lens
    if len(tlens) != len(rows):
        raise SystemExit(
            f"union npz has {len(tlens)} trajectories, selected rows="
            f"{len(rows)}; use matching selected/union files")
    if not np.array_equal(lengths, tlens):
        bad = np.where(lengths != tlens)[0][:10]
        raise SystemExit(
            "response lengths differ between selected rows and union npz "
            f"(first mismatches: {bad.tolist()}); the positions/union files "
            "are not aligned")

    coff = np.concatenate([[0], np.cumsum(tlens)])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(n, dtype=np.int64) for n in lens])
    idx = coff[rt] + rp
    U = np.empty((len(u_ids), u_ids.shape[1]), dtype=np.int32)
    U[idx] = u_ids

    pz = np.load(args.positions_npz)
    sorted_traj = np.repeat(np.arange(len(rows), dtype=np.int64), tlens)
    sorted_pos = np.concatenate(
        [np.arange(n, dtype=np.int64) for n in tlens])
    if not np.array_equal(pz["traj"].astype(np.int64), sorted_traj) or \
       not np.array_equal(pz["pos"].astype(np.int64), sorted_pos):
        raise SystemExit(
            "positions npz is not aligned with the union npz "
            "(expected rows sorted by trajectory index, all positions)")

    flag = pz[args.flag].astype(bool)
    if args.max_positions:
        keep = np.where(flag)[0][:args.max_positions]
        flag = np.zeros_like(flag)
        flag[keep] = True
    sel_rows = np.where(flag)[0]
    if len(sel_rows) == 0:
        raise SystemExit(f"flag {args.flag!r} selects no positions")
    sel_map = {int(r): i for i, r in enumerate(sel_rows)}
    n_sel, K = len(sel_rows), U.shape[1]
    log(f"flag={args.flag} selected={n_sel} union_K={K} device={args.device}")
    if args.dry_run:
        counts = np.bincount(
            pz["traj"].astype(np.int64)[sel_rows],
            minlength=len(rows)).astype(int)
        log(f"dry-run OK; positions per traj (nonzero): "
            f"{[(i, int(c)) for i, c in enumerate(counts) if c]}")
        return

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA requested but torch.cuda.is_available() is False; "
            "use --device cpu or run on a GPU machine")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    summary = {
        "flag": args.flag,
        "positions_npz": str(Path(args.positions_npz).resolve()),
        "union_npz": str(Path(args.union_npz).resolve()),
        "data": str(Path(args.data).resolve()),
        "selected": str(Path(args.selected).resolve()),
        "n_positions": int(n_sel),
        "topk": int(args.topk),
        "device": args.device,
        "models": {name: str(Path(path).expanduser().resolve())
                   for name, path in specs},
        "elapsed_sec": {},
    }

    for name, path in specs:
        log(f"loading {name}: {path}")
        model = load_model(path, args.device, args.threads)
        s_lp = np.zeros((n_sel, K), dtype=np.float16)
        lz_full = np.zeros(n_sel, dtype=np.float32)
        top_ids = np.zeros((n_sel, args.topk), dtype=np.int32)
        top_lp = np.zeros((n_sel, args.topk), dtype=np.float16)
        t0 = time.time()
        with torch.inference_mode():
            for ti, row in enumerate(rows):
                lo = int(coff[ti])
                rr = len(row["response_ids"])
                if not flag[lo:lo + rr].any():
                    continue
                prompt = row["prompt_ids"]
                resp = row["response_ids"]
                for s0 in range(0, rr, args.segment):
                    s1 = min(rr, s0 + args.segment)
                    L = s1 - s0
                    if not flag[lo + s0:lo + s1].any():
                        continue
                    ids = torch.tensor([prompt + resp[:s1]],
                                       dtype=torch.long,
                                       device=args.device)
                    logits = model(input_ids=ids,
                                   logits_to_keep=L + 1).logits[0, :L, :]
                    for c0 in range(0, L, args.chunk):
                        c1 = min(L, c0 + args.chunk)
                        cs = lo + s0 + c0
                        ce = lo + s0 + c1
                        local = np.where(flag[cs:ce])[0]
                        if len(local) == 0:
                            continue
                        uu = torch.from_numpy(U[cs + local]).long()
                        lg = logits[c0:c1][
                            torch.from_numpy(local).to(args.device)].float()
                        uu = uu.to(args.device)
                        valid = uu >= 0
                        gathered = torch.gather(
                            lg, 1, uu.clamp_min(0)).masked_fill(
                                ~valid, -float("inf"))
                        lz = torch.logsumexp(lg, dim=1)
                        tv, ti10 = lg.topk(args.topk, dim=1)
                        rows_dst = np.array(
                            [sel_map[int(x)] for x in (cs + local)])
                        s_lp[rows_dst] = gathered.cpu().numpy().astype(
                            np.float16)
                        lz_full[rows_dst] = lz.cpu().numpy()
                        top_ids[rows_dst] = ti10.cpu().numpy().astype(
                            np.int32)
                        top_lp[rows_dst] = (tv - lz[:, None]).cpu().numpy(
                        ).astype(np.float16)
                    del logits, ids
                log(f"  {name}: traj {ti:2d} elapsed={time.time() - t0:.0f}s")
        arrays[f"u_logp_{name}"] = s_lp
        arrays[f"lz_{name}"] = lz_full
        arrays[f"top_ids_{name}"] = top_ids
        arrays[f"top_lp_{name}"] = top_lp
        summary["elapsed_sec"][name] = float(time.time() - t0)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    np.savez_compressed(
        out,
        row=sel_rows.astype(np.int64),
        traj=pz["traj"].astype(np.int32)[sel_rows],
        pos=pz["pos"].astype(np.int32)[sel_rows],
        u_ids=U[sel_rows].astype(np.int32),
        model_names=np.array(names),
        flag=np.array(args.flag),
        **arrays,
    )
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"wrote {out} and {summary_path}")


if __name__ == "__main__":
    main()
