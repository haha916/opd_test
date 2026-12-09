#!/usr/bin/env python
"""Build the round-3 LH random-control masks (lh_rand_ctrl_20261203).

Question (user 2026-12-03 plan): the two *rule* arms (lh_rule / lh_rule_rev)
recover teacher LL/HL about equally, which only shows the two specific splits
are close.  "Any 190 LH positions with RKL work" is still untested.  This run
keeps HL fixed to FKL (same 380 positions as the rule arms) and assigns RKL to
a *random* 190 of the same 380 LH positions, with 3 independent masks:

  lh_rand_s1/s2/s3 : HL -> FKL (380); LH -> random 190 RKL / 190 FKL

Every arm has exactly the same 760 training positions and the same
570 FKL / 190 RKL budget as lh_rule / lh_rule_rev, so
``lh_rand_sX - lh_rule`` isolates "score-chosen RKL vs random RKL".

Outputs (written to --out-dir)
------------------------------
positions_lh_rand.npz   everything from positions_lh_rule.npz plus per-seed
                        flags lh_rand_s{1,2,3}_rkl (190 LH, RKL) and
                        mix_fkl_lh_rand_s{1,2,3} (570 = 380 HL + 190 LH)
positions_mixed.npz     verbatim copy of the parent task's file (the merged
                        6-arm analyzer hard-codes this name)
config.json             all 9 arms (6 carried over + 3 new) + pre-registered
                        checks
mask_summary.json       per-seed balance stats, cross-seed overlap, counts
README_zh.md            run instructions

Example
-------
  python -I scripts/analysis/build_lh_rand_positions.py \
    --positions-npz tasks/mixed_loss_3arm_20261202/positions_lh_rule.npz \
    --out-dir tasks/lh_rand_ctrl_20261203
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PARENT = REPO / "tasks/mixed_loss_3arm_20261202"
DEFAULT_SRC = PARENT / "positions_lh_rule.npz"
DEFAULT_SEEDS = [20261204, 20261205, 20261206]
N_RKL = 190


def dist(v):
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)),
            "p10": float(np.quantile(v, 0.10)),
            "median": float(np.median(v)),
            "p90": float(np.quantile(v, 0.90))}


def smd(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def group_balance(d, rkl_idx, fkl_idx):
    out = {}
    for m in ("rkl", "fkl", "hs", "ht"):
        out[m] = {
            "rkl_group": dist(d[m][rkl_idx]),
            "fkl_group": dist(d[m][fkl_idx]),
            "smd": smd(d[m][rkl_idx], d[m][fkl_idx]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions-npz", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-masks", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--n-rkl", type=int, default=N_RKL)
    args = ap.parse_args()

    src = Path(args.positions_npz)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seed_masks
    if len(seeds) < 1:
        raise SystemExit("need at least one mask seed")

    d = dict(np.load(src))
    n = len(d["traj"])
    hl = d["mix_hl_380"].astype(bool)
    lh = d["mix_lh_380"].astype(bool)
    lh_idx = np.where(lh)[0]
    hl_idx = np.where(hl)[0]
    if len(lh_idx) != 380 or len(hl_idx) != 380:
        raise SystemExit(f"expected 380/380, got {len(hl_idx)}/{len(lh_idx)}")
    if int((hl & lh).sum()) != 0:
        raise SystemExit("HL/LH flags overlap")

    # reference split (lh_rule: high p_T -> RKL) for the balance comparison
    rule_rkl = d["lh_high_pt_s1"].astype(bool) if "lh_high_pt_s1" in d else None

    masks = {}
    for i, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        rkl_local = np.sort(rng.choice(len(lh_idx), args.n_rkl, replace=False))
        rkl_mask = np.zeros(n, dtype=bool)
        rkl_mask[lh_idx[rkl_local]] = True
        fkl_mask = hl | (lh & ~rkl_mask)
        name = f"s{i}"
        masks[name] = {"seed": seed, "rkl": rkl_mask, "fkl": fkl_mask}

        assert int(rkl_mask.sum()) == args.n_rkl
        assert int(fkl_mask.sum()) == 380 + args.n_rkl
        assert int((fkl_mask & hl).sum()) == 380
        assert int((rkl_mask & hl).sum()) == 0
        assert int((rkl_mask & ~lh).sum()) == 0

    # cross-seed overlap: how many LH positions are RKL in k of the masks
    stacked = np.stack([masks[m]["rkl"][lh_idx] for m in masks])
    k_counts = stacked.sum(axis=0)
    overlap = {f"rkl_in_{k}_of_{len(masks)}_masks":
               int((k_counts == k).sum()) for k in range(len(masks) + 1)}

    # ---- write npz ---------------------------------------------------------
    out_npz = out_dir / "positions_lh_rand.npz"
    payload = dict(d)
    for i, (name, m) in enumerate(masks.items(), start=1):
        payload[f"lh_rand_{name}_rkl"] = m["rkl"]
        payload[f"mix_fkl_lh_rand_{name}"] = m["fkl"]
    np.savez_compressed(out_npz, **payload)

    # analyzer hard-codes positions_mixed.npz in --task-dir: copy verbatim
    parent_mixed = PARENT / "positions_mixed.npz"
    if parent_mixed.exists() and parent_mixed.resolve() != (out_dir / "positions_mixed.npz").resolve():
        shutil.copy2(parent_mixed, out_dir / "positions_mixed.npz")

    # ---- stats -------------------------------------------------------------
    arm_stats = {}
    for name, m in masks.items():
        lh_rkl_idx = np.where(m["rkl"])[0]
        lh_fkl_idx = np.where(lh & ~m["rkl"])[0]
        arm_stats[f"lh_rand_{name}"] = {
            "seed": m["seed"],
            "counts": {
                "HL_rkl": 0, "HL_fkl": int(hl.sum()),
                "LH_rkl": int(m["rkl"].sum()),
                "LH_fkl": int((lh & ~m["rkl"]).sum()),
            },
            "balance_lh": group_balance(d, lh_rkl_idx, lh_fkl_idx),
        }
    if rule_rkl is not None and int((rule_rkl & lh).sum()) == N_RKL:
        arm_stats["lh_rule(reference)"] = {
            "seed": "lh_high_pt_s1",
            "counts": {"HL_rkl": 0, "HL_fkl": int(hl.sum()),
                       "LH_rkl": int(rule_rkl.sum()),
                       "LH_fkl": int((lh & ~rule_rkl).sum())},
            "balance_lh": group_balance(d, np.where(rule_rkl)[0],
                                        np.where(lh & ~rule_rkl)[0]),
        }
    arm_stats["lh_rule_rev(reference)"] = {
        "seed": "lh_low_pt_s1 (RKL = low p_T)" if "lh_low_pt_s1" in d else None,
        "counts": None,
        "balance_lh": None,
    }
    if "lh_low_pt_s1" in d:
        rev_rkl = d["lh_low_pt_s1"].astype(bool)
        arm_stats["lh_rule_rev(reference)"] = {
            "seed": "lh_low_pt_s1",
            "counts": {"HL_rkl": 0, "HL_fkl": int(hl.sum()),
                       "LH_rkl": int(rev_rkl.sum()),
                       "LH_fkl": int((lh & ~rev_rkl).sum())},
            "balance_lh": group_balance(d, np.where(rev_rkl)[0],
                                        np.where(lh & ~rev_rkl)[0]),
        }
    else:
        arm_stats.pop("lh_rule_rev(reference)")

    summary = {
        "source_npz": str(src),
        "out_npz": str(out_npz),
        "seed_masks": seeds,
        "n_lh": int(lh.sum()),
        "n_rkl_per_mask": args.n_rkl,
        "cross_seed_overlap": overlap,
        "arms": arm_stats,
        "notes": {
            "design": ("HL fixed FKL (same 380 as lh_rule/lh_rule_rev); LH "
                       "random 190 RKL / 190 FKL, 3 independent masks; every "
                       "arm 570 FKL / 190 RKL on the same 760 positions"),
            "contrast": "lh_rand_sX - lh_rule isolates score-chosen vs random RKL",
        },
    }
    with open(out_dir / "mask_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---- config.json: 6 carried-over arms + 3 new --------------------------
    parent_cfg_path = PARENT / "config.json"
    cfg = json.load(open(parent_cfg_path)) if parent_cfg_path.exists() else {}
    arms = dict(cfg.get("arms", {}))
    for name, m in masks.items():
        arms[f"lh_rand_{name}"] = {
            "model": f"lh_rand_{name}",
            "flag": "mix_common_760",
            "fkl_flag": f"mix_fkl_lh_rand_{name}",
            "loss": "mixed",
            "assignment": f"HL->FKL; LH random 190 RKL / 190 FKL (mask seed {m['seed']})",
            "counts": {"HL_rkl": 0, "HL_fkl": 380, "LH_rkl": 190, "LH_fkl": 190},
            "purpose": ("round-3 random control: does ANY 190-position RKL "
                        "subset recover what the p_T rule selects, or is the "
                        "rule's specific split doing the work"),
        }
    new_cfg = {
        "task": out_dir.name,
        "parent_task": str(PARENT.name),
        "positions_npz": str(out_npz),
        "common_flag": "mix_common_760",
        "n_common": 760,
        "quadrants": cfg.get("quadrants", {
            "HL": {"flag": "mix_hl_380", "n": 380},
            "LH": {"flag": "mix_lh_380", "n": 380}}),
        "arms": arms,
        "training": cfg.get("training", {
            "steps": 200, "lr": 3e-6, "batch_size": 64, "seed": 0,
            "weight_decay": 0.01, "grad_clip": 1.0,
            "max_response": 7168, "segment": 2048, "chunk": 128}),
        "pre_registered": {
            "check1_teacher_LL": ("teacher LL 中 top-1 一致、base KL Q4/Q5 的"
                                  " ΔRKL：随机 190 个 RKL 能否保住规则臂定位的"
                                  "那批位置（analyze_ll_strata.py，"
                                  "arm-a=lh_rand_sX, arm-b=lh_rule / lh_rule_rev）"),
            "check2_lh_local": ("heldout 和 teacher 的 LH 局部 total Δ："
                                "lh_rule > lh_rand 的增益相对随机分配有多大"),
            "check3_downstream": ("新题生成正确率：规则选点的局部收益能否迁移"
                                  "（acc@8 为主，pass@8 为辅，逐题配对 "
                                  "bootstrap）"),
            "decision": ("若随机臂也能恢复 teacher LL/HL 且生成指标不落后，"
                         "则 p_T(学生 top-1) 只是'预测局部 KL 改善'的特征而"
                         "非必需；若规则臂在预先选定的生成指标上也优于随机臂，"
                         "再用新题 + 独立训练复现"),
        },
        "mask_summary": "tasks/%s/mask_summary.json" % out_dir.name,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(new_cfg, f, indent=2, ensure_ascii=False)

    print(json.dumps({"out_npz": str(out_npz),
                      "cross_seed_overlap": overlap,
                      "per_seed_smd_lh": {
                          k: {m: v["smd"] for m, v in
                              s["balance_lh"].items()}
                          for k, s in arm_stats.items()
                          if s.get("balance_lh")}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
