#!/usr/bin/env python
"""Merge per-arm eval outputs into the combined files used by the analyses.

The eval scripts load teacher + every student simultaneously, so on a 32 GB
GPU they cannot evaluate base + 8 arms in one process.  ``run_train_eval.sh``
therefore runs each stage per arm (``base`` + one arm) and this script merges:

  per_arm/pool_<arm>.npz            -> eval/pool_position_kl.npz
  per_arm/holdout_<arm>.json        -> eval/holdout_repl64.json
  per_arm/holdout_pos_<arm>.npz     -> eval/holdout_position_kl.npz
  per_arm/teacher_eval_<arm>.json   -> eval/teacher_eval_kl.json
  per_arm/teacher_pos_<arm>.npz     -> eval/teacher_position_kl.npz

It also writes ``eval/teacher_eval_summary.md`` (overall + per-benchmark
reductions for every arm) and ``eval/holdout_summary.md``.

Example:
  python -I scripts/analysis/merge_per_arm_evals.py \
    --per-arm-dir outputs/bal_quad_20261128/eval/per_arm \
    --arms hh_rkl hh_fkl hl_rkl hl_fkl lh_rkl lh_fkl ll_rkl ll_fkl \
    --out-dir outputs/bal_quad_20261128/eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def merge_npz(per, arms, prefix, out_path):
    files = [per / f"{prefix}_{a}.npz" for a in arms]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing per-arm npz: {missing}")
    first = load_npz(files[0])
    out = dict(first)
    shared_keys = [k for k in first if not k.startswith(("rkl_", "fkl_"))]
    identity_keys = {"traj", "pos", "row", "bench_id"}
    for i, (arm, f) in enumerate(zip(arms, files)):
        d = load_npz(f)
        for k in shared_keys:
            if k not in d:
                raise SystemExit(f"{f} missing shared key {k!r}")
            a, b = first[k], d[k]
            if k in identity_keys:
                ok = np.array_equal(a, b)
            elif np.issubdtype(a.dtype, np.floating):
                ok = np.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True)
            else:
                # e.g. top1match_base: a near-tie could flip in principle
                ok = np.array_equal(a, b)
            if not ok:
                if k in identity_keys:
                    raise SystemExit(
                        f"{f}: alignment key {k!r} differs from {files[0]}")
                log(f"WARNING: {f.name}: shared key {k!r} differs; "
                    f"using {files[0].name}")
        out[f"rkl_{arm}"] = d[f"rkl_{arm}"]
        out[f"fkl_{arm}"] = d[f"fkl_{arm}"]
    np.savez_compressed(out_path, **out)
    log(f"merged {out_path.name}: {len(arms)} arms, "
        f"{len(out['rkl_' + arms[0]])} positions")


def _recompute_reductions(out):
    base = out["models"]["base"]
    for name, rec in out["models"].items():
        for k in ("rkl", "fkl", "jsd"):
            if k in rec and k in base and base[k]:
                rec[f"{k}_reduction"] = (base[k] - rec[k]) / base[k]
        for bench, brec in rec.get("by_bench", {}).items():
            bb = base.get("by_bench", {}).get(bench)
            if not bb:
                continue
            for k in ("rkl", "fkl", "jsd"):
                if k in brec and k in bb and bb[k]:
                    brec[f"{k}_reduction"] = (bb[k] - brec[k]) / bb[k]


def merge_json(per, arms, prefix, out_path, kind):
    files = [per / f"{prefix}_{a}.json" for a in arms]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing per-arm json: {missing}")
    first = json.loads(files[0].read_text())
    out = dict(first)
    models = {}
    elapsed = 0.0
    npos = None
    for f in files:
        d = json.loads(f.read_text())
        elapsed += float(d.get("elapsed_s", 0.0))
        for name, rec in d["models"].items():
            if name in models:
                continue
            if npos is None:
                npos = rec.get("n_positions")
            elif rec.get("n_positions") != npos:
                log(f"WARNING: {f} model {name} n_positions="
                    f"{rec.get('n_positions')} != {npos}")
            models[name] = rec
    if "base" not in models:
        raise SystemExit("merged json has no base model")
    out["models"] = models
    out["elapsed_s"] = elapsed
    _recompute_reductions(out)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"merged {out_path.name}: {len(models)} models ({kind})")
    return out


def fmt_pct(x):
    return f"{100 * x:+.1f}%" if x is not None else "n/a"


def write_teacher_summary(out_dir, merged, arms, bench_order):
    L = [
        "# Teacher eval KL: per-arm summary",
        "",
        "Teacher-generated aime24/aime25/amc23 trajectories (n=4, 32k),",
        "full-vocab RKL/FKL. Reduction is relative to base.",
        "",
        "## Overall",
        "",
        "| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |",
        "|---|---:|---:|---:|---:|",
    ]
    base = merged["models"]["base"]
    L.append(f"| base | {base['rkl']:.4f} | - | {base['fkl']:.4f} | - |")
    for a in arms:
        r = merged["models"].get(a)
        if not r:
            continue
        L.append(f"| {a} | {r['rkl']:.4f} | {fmt_pct(r.get('rkl_reduction'))} | "
                 f"{r['fkl']:.4f} | {fmt_pct(r.get('fkl_reduction'))} |")
    for b in bench_order:
        L += [
            "",
            f"## {b}",
            "",
            "| arm | RKL base → arm | RKL red. | FKL base → arm | FKL red. |",
            "|---|---:|---:|---:|---:|",
        ]
        bb = base["by_bench"][b]
        L.append(f"| base | {bb['rkl']:.4f} | - | {bb['fkl']:.4f} | - |")
        for a in arms:
            r = merged["models"].get(a, {}).get("by_bench", {}).get(b)
            if not r:
                continue
            L.append(f"| {a} | {r['rkl']:.4f} | "
                     f"{fmt_pct(r.get('rkl_reduction'))} | "
                     f"{r['fkl']:.4f} | {fmt_pct(r.get('fkl_reduction'))} |")
    (out_dir / "teacher_eval_summary.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out_dir / 'teacher_eval_summary.md'}")


def write_heldout_summary(out_dir, merged, arms):
    L = [
        "# Held-out repl64 KL: per-arm summary",
        "",
        "| arm | RKL red. | FKL red. | JSD red. |",
        "|---|---:|---:|---:|",
    ]
    for a in arms:
        r = merged["models"].get(a)
        if not r:
            continue
        L.append(f"| {a} | {fmt_pct(r.get('rkl_reduction'))} | "
                 f"{fmt_pct(r.get('fkl_reduction'))} | "
                 f"{fmt_pct(r.get('jsd_reduction'))} |")
    (out_dir / "holdout_summary.md").write_text("\n".join(L) + "\n")
    log(f"wrote {out_dir / 'holdout_summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-arm-dir", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-teacher", action="store_true")
    ap.add_argument("--skip-heldout", action="store_true")
    ap.add_argument("--skip-pool", action="store_true")
    args = ap.parse_args()

    per = Path(args.per_arm_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = list(args.arms)

    if not args.skip_pool:
        merge_npz(per, arms, "pool", out_dir / "pool_position_kl.npz")

    if not args.skip_heldout:
        hold = merge_json(per, arms, "holdout", out_dir / "holdout_repl64.json",
                          "heldout aggregate")
        write_heldout_summary(out_dir, hold, arms)
        merge_npz(per, arms, "holdout_pos",
                  out_dir / "holdout_position_kl.npz")

    if not args.skip_teacher:
        teach = merge_json(per, arms, "teacher_eval",
                           out_dir / "teacher_eval_kl.json",
                           "teacher aggregate")
        merge_npz(per, arms, "teacher_pos",
                  out_dir / "teacher_position_kl.npz")
        # keep the base's benchmark order (aime24, aime25, amc23)
        bench_order = list(teach["models"]["base"].get("by_bench", {}).keys())
        write_teacher_summary(out_dir, teach, arms, bench_order)


if __name__ == "__main__":
    main()
