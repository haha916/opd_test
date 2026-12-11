#!/usr/bin/env python
"""Analyze the H_S < H_T gate on the fixed 64-trajectory pool.

Computes, for the base student and optionally for replayed checkpoints:
  - gate geometry by group (selected H_S<H_T vs complement): H_S/H_T,
    p_S(y)/p_T(y), p_S(teacher top1)/p_T(teacher top1), top1 agreement,
    top5 mass, RKL mean and share;
  - RKL decomposition by top1 same/diff and over/under-cover;
  - endpoint stats by base group and by the checkpoint's current mask.

The base data is `outputs/long_run_20261112/rkl/step_0001.npz` (first
optimizer step, 64 fixed trajectories, 86,803 positions, student/teacher
top-60 union, union mass ~0.9995).

Checkpoint log-probs are produced by

  python -I scripts/analysis/record_checkpoint_union_logp_cpu.py \
    --checkpoint <ckpt> --positions-npz /tmp/positions_all.npz --flag all \
    --out-dir <out> --threads 20

where /tmp/positions_all.npz contains `all = np.ones(86803, bool)`.

Example:
  python -I scripts/analysis/analyze_entropy_gate_regime.py \
    --ckpt-logp dyn270=outputs/entropy_dyn_lr3e6_20261117/checkpoint_logp/checkpoint_logp.npz \
                all250=outputs/allrkl_ckpt_20261114/rkl/step_0250_checkpoint_logp/checkpoint_logp.npz \
    --out-json outputs/entropy_gate_regime_20261118/analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "outputs/multiquery_fixed_20261109/teacher_logp.jsonl"
SELECTED = REPO / "outputs/multiquery_fixed_20261109/state_diversity/selected_64.json"
BASE_NPZ = REPO / "outputs/long_run_20261112/rkl/step_0001.npz"


def load_pool(base_npz, data, selected):
    rows = [json.loads(line) for line in open(data)]
    sel = json.load(open(selected))
    b = np.load(base_npz, allow_pickle=True)
    u = b["u_ids"]
    s_raw = b["u_s_logp"].astype(np.float64)
    t_raw = b["u_t_logp"].astype(np.float64)
    tr = b["traj_indices_all"]
    lens = np.diff(b["offsets_all"])
    n, k = u.shape
    tlens = np.zeros(64, dtype=int)
    tlens[tr] = lens
    coff = np.concatenate([[0], np.cumsum(tlens)])
    rt = np.repeat(tr, lens)
    rp = np.concatenate([np.arange(x) for x in lens])
    idx = coff[rt] + rp
    valid = u >= 0
    y = np.array([rows[sel[rt[i]]]["response_ids"][rp[i]] for i in range(n)])
    return dict(u=u, s_raw=s_raw, t_raw=t_raw, valid=valid, idx=idx, y=y,
                n=n, k=k)


def renormalize(raw, valid):
    ls = np.logaddexp.reduce(np.where(valid, raw, -np.inf), axis=1)
    lp = np.where(valid, raw - ls[:, None], 0.0)
    p = np.where(valid, np.exp(lp), 0.0)
    return lp, p, np.exp(ls)


def topk_mass(p, k):
    return -np.partition(-p, k - 1, axis=1)[:, :k].sum(1)


def position_stats(p, lp, pt, tlp, u, y):
    n = p.shape[0]
    h_s = -(p * lp).sum(1)
    h_t = -(pt * tlp).sum(1)
    rkl = np.maximum((p * (lp - tlp)).sum(1), 0.0)
    ti = pt.argmax(1)
    si = p.argmax(1)
    t1 = pt[np.arange(n), ti]
    s_on_t1 = p[np.arange(n), ti]
    ys = (u == y[:, None])
    has_y = ys.any(1)
    yi = ys.argmax(1)
    p_sy = np.where(has_y, p[np.arange(n), yi], np.nan)
    p_ty = np.where(has_y, pt[np.arange(n), yi], np.nan)
    return dict(h_s=h_s, h_t=h_t, rkl=rkl, ti=ti, si=si, t1=t1,
                s_on_t1=s_on_t1, p_sy=p_sy, p_ty=p_ty, has_y=has_y,
                top5=topk_mass(p, 5), top5_t=topk_mass(pt, 5))


def group_summary(st, mask, total_rkl):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "share": float(mask.mean()),
        "h_s": float(st["h_s"][mask].mean()),
        "h_t": float(st["h_t"][mask].mean()),
        "p_s_y": float(np.nanmean(st["p_sy"][mask])),
        "p_t_y": float(np.nanmean(st["p_ty"][mask])),
        "p_s_t1t": float(st["s_on_t1"][mask].mean()),
        "p_t_t1t": float(st["t1"][mask].mean()),
        "frac_p_sy_gt_p_ty": float(np.nanmean(
            (st["p_sy"][mask] > st["p_ty"][mask]).astype(float))),
        "frac_over_cover": float((st["s_on_t1"][mask] > st["t1"][mask]).mean()),
        "top1_agree": float((st["si"][mask] == st["ti"][mask]).mean()),
        "top5": float(st["top5"][mask].mean()),
        "top5_teacher": float(st["top5_t"][mask].mean()),
        "rkl_mean": float(st["rkl"][mask].mean()),
        "rkl_median": float(np.median(st["rkl"][mask])),
        "rkl_share_total": float(st["rkl"][mask].sum() / total_rkl),
    }


def decompose(st, name, masks, total_rkl):
    out = []
    same = st["si"] == st["ti"]
    over = st["s_on_t1"] > st["t1"]
    for label, mask in masks:
        for sub_label, sub_mask in [
            ("top1 same", mask & same),
            ("top1 diff", mask & ~same),
            ("over-cover", mask & over),
            ("under-cover", mask & ~over),
        ]:
            n = int(sub_mask.sum())
            if n == 0:
                continue
            out.append({
                "group": label,
                "subgroup": sub_label,
                "token_share": float(sub_mask.mean()),
                "rkl_share_total": float(st["rkl"][sub_mask].sum() / total_rkl),
                "rkl_mean": float(st["rkl"][sub_mask].mean()),
                "rkl_median": float(np.median(st["rkl"][sub_mask])),
            })
    return out


def summarize(st, label):
    total_rkl = float(st["rkl"].sum())
    lt = st["h_s"] < st["h_t"]
    groups = {
        "selected_lt": group_summary(st, lt, total_rkl),
        "complement": group_summary(st, ~lt, total_rkl),
    }
    decomposition = decompose(
        st, label,
        [("selected", lt), ("complement", ~lt), ("all", np.ones(st["h_s"].shape[0], bool))],
        total_rkl,
    )
    same = st["si"] == st["ti"]
    out = {
        "global": {
            "n": int(len(st["h_s"])),
            "h_s": float(st["h_s"].mean()),
            "h_t": float(st["h_t"].mean()),
            "mean_dh": float((st["h_s"] - st["h_t"]).mean()),
            "rkl_mean": float(st["rkl"].mean()),
            "rkl_sum": total_rkl,
            "selected_share": float(lt.mean()),
            "selected_rkl_share": float(st["rkl"][lt].sum() / total_rkl),
        },
        "groups": groups,
        "decomposition": decomposition,
    }
    sel = lt
    for name, sub in [
        ("selected_top1_same", sel & same),
        ("selected_top1_diff", sel & ~same),
    ]:
        if sub.sum() == 0:
            continue
        out[name] = {
            "n": int(sub.sum()),
            "share_of_selected": float(sub.sum() / max(sel.sum(), 1)),
            "rkl_share_of_selected": float(
                st["rkl"][sub].sum() / max(st["rkl"][sel].sum(), 1e-12)),
            "h_s": float(st["h_s"][sub].mean()),
            "h_t": float(st["h_t"][sub].mean()),
            "rkl_mean": float(st["rkl"][sub].mean()),
            "p_s_y": float(np.nanmean(st["p_sy"][sub])),
            "p_t_y": float(np.nanmean(st["p_ty"][sub])),
            "p_s_top1": float(st["s_on_t1"][sub].mean()),
            "p_t_top1": float(st["t1"][sub].mean()),
            "top5": float(st["top5"][sub].mean()),
            "top1_agree": float((st["si"][sub] == st["ti"][sub]).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-npz", default=str(BASE_NPZ))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--selected", default=str(SELECTED))
    ap.add_argument("--ckpt-logp", nargs="*", default=[],
                    help="name=path to record_checkpoint_union_logp_cpu.py output")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    pool = load_pool(args.base_npz, args.data, args.selected)
    u, valid, idx = pool["u"], pool["valid"], pool["idx"]
    s_lp, p_s, mass_s = renormalize(pool["s_raw"], valid)
    t_lp, p_t, mass_t = renormalize(pool["t_raw"], valid)
    base_st = position_stats(p_s, s_lp, p_t, t_lp, u, pool["y"])
    result = {
        "base": summarize(base_st, "base"),
        "base_union_mass": {"student": float(mass_s.mean()),
                            "teacher": float(mass_t.mean())},
        "checkpoints": {},
    }

    print("=== BASE ===")
    print(json.dumps(result["base"]["global"], indent=2))
    for name, stat in result["base"]["groups"].items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in stat.items() if k != "n"})

    for spec in args.ckpt_logp:
        name, path = spec.split("=", 1)
        z = np.load(path)
        ck_raw = z["s_lp200"].astype(np.float64)[idx]
        ck_lz = z["lz_full"].astype(np.float64)[idx]
        raw = ck_raw - ck_lz[:, None]
        if not np.array_equal(z["u_ids"][idx], u):
            raise SystemExit(f"{name}: union ids do not match base pool")
        ck_lp, p_ck, mass = renormalize(raw, valid)
        st = position_stats(p_ck, ck_lp, p_t, t_lp, u, pool["y"])
        ck_summary = summarize(st, name)
        ck_summary["union_mass"] = float(mass.mean())
        # endpoints by base group and by current mask
        base_lt = base_st["h_s"] < base_st["h_t"]
        base_gt = ~base_lt
        cur_lt = st["h_s"] < st["h_t"]
        by_base = {}
        for label, m in [("base_lt", base_lt), ("base_gt", base_gt)]:
            by_base[label] = {
                "n": int(m.sum()),
                "h_s_base": float(base_st["h_s"][m].mean()),
                "h_s_ckpt": float(st["h_s"][m].mean()),
                "h_t": float(st["h_t"][m].mean()),
                "p_s_t1t_base": float(base_st["s_on_t1"][m].mean()),
                "p_s_t1t_ckpt": float(st["s_on_t1"][m].mean()),
                "rkl_base": float(base_st["rkl"][m].mean()),
                "rkl_ckpt": float(st["rkl"][m].mean()),
                "top5_base": float(base_st["top5"][m].mean()),
                "top5_ckpt": float(st["top5"][m].mean()),
                "top1_agree_ckpt": float((st["si"][m] == st["ti"][m]).mean()),
            }
        by_mask = {}
        for label, m in [("current_lt", cur_lt), ("current_ge", ~cur_lt)]:
            by_mask[label] = group_summary(st, m, float(st["rkl"].sum()))
        same = st["si"] == st["ti"]
        cur_sub = {}
        for label, m in [("current_lt_same_top1", cur_lt & same),
                         ("current_lt_diff_top1", cur_lt & ~same)]:
            cur_sub[label] = {
                "n": int(m.sum()),
                "share_of_current_mask": float(m.sum() / max(cur_lt.sum(), 1)),
                "h_s": float(st["h_s"][m].mean()),
                "h_t": float(st["h_t"][m].mean()),
                "p_s_t1t": float(st["s_on_t1"][m].mean()),
                "p_t_t1t": float(st["t1"][m].mean()),
                "top5": float(st["top5"][m].mean()),
                "rkl_mean": float(st["rkl"][m].mean()),
                "rkl_share_of_mask": float(
                    st["rkl"][m].sum() / max(st["rkl"][cur_lt].sum(), 1e-12)),
            }
        ck_summary["by_base_group"] = by_base
        ck_summary["by_current_mask"] = by_mask
        ck_summary["current_mask_subgroups"] = cur_sub
        ck_summary["current_mask_share_of_total_rkl"] = float(
            st["rkl"][cur_lt].sum() / max(st["rkl"].sum(), 1e-12))
        result["checkpoints"][name] = ck_summary
        print(f"\n=== {name} ===")
        print(json.dumps(ck_summary["global"], indent=2))
        for k, v in by_base.items():
            print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv
                      for kk, vv in v.items()})
        print("current mask share", ck_summary["global"]["selected_share"],
              "rkl share", ck_summary["current_mask_share_of_total_rkl"])
        print("current mask subgroups", json.dumps(cur_sub, indent=2))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
