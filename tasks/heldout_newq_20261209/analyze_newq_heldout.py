#!/usr/bin/env python
"""Analyze heldout_newq_20261209 per-position npz files.

For each set (dapo_newq / evalset) x arm npz (columns: base + one arm):
overall + stratified (teacher-entropy ht bands, top1match, bench for
evalset) RKL-channel and FKL-channel reductions vs base.  Writes
eval/REPORT_zh.md.  CPU-only, rerunnable any time from the saved npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SETS = ["dapo_newq", "evalset"]
BENCHES = ["aime24", "aime25", "amc23"]


def red(base, arm):
    return (base - arm) / base if base else 0.0


def reductions(npz, mask):
    arm_keys = [k[4:] for k in npz.files
                if k.startswith("rkl_") and k != "rkl_base"]
    if not arm_keys:
        return None
    arm = arm_keys[0]
    m = np.asarray(mask)
    if m.sum() == 0:
        return (arm, 0, 0.0, 0.0)
    d_r = red(float(npz["rkl_base"][m].mean()),
              float(npz[f"rkl_{arm}"][m].mean()))
    d_f = red(float(npz["fkl_base"][m].mean()),
              float(npz[f"fkl_{arm}"][m].mean()))
    return (arm, int(m.sum()), d_r, d_f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir",
                    default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    task = Path(args.task_dir)
    files = sorted(task.glob("eval/*.npz"))
    if not files:
        raise SystemExit("no eval/*.npz found")

    by_set: dict[str, list] = {}
    for npz_path in files:
        set_name, arm = npz_path.stem.split("__", 1)
        by_set.setdefault(set_name, []).append((arm, npz_path, np.load(npz_path)))

    lines = ["# 新题 heldout（dapo_newq + evalset）逐位 KL 评测",
             "",
             "Δ = (base − arm)/base，正 = 更接近 teacher。",
             "每个 npz 的列 = base + 单个 arm（run_gen_eval.sh 逐臂评测后合并）。",
             ""]

    for set_name in SETS:
        if set_name not in by_set:
            continue
        arms = by_set[set_name]
        ref = arms[0][2]  # base features identical across arms of a set
        lines += [f"## set = {set_name}", ""]
        lines += ["| arm | n | base RKL | RKL 降幅 | base FKL | FKL 降幅 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, _, npz in arms:
            b_r, b_f = float(npz["rkl_base"].mean()), float(npz["fkl_base"].mean())
            d_r = red(b_r, float(npz[f"rkl_{arm}"].mean()))
            d_f = red(b_f, float(npz[f"fkl_{arm}"].mean()))
            lines.append(f"| {arm} | {len(npz['traj'])} | {b_r:.4f} | {d_r:+.1%} "
                         f"| {b_f:.4f} | {d_f:+.1%} |")
        lines.append("")

        ht = ref["ht_base"]
        bands = [("ht<0.2", ht < 0.2),
                 ("ht0.2-0.5", (ht >= 0.2) & (ht < 0.5)),
                 ("ht0.5-0.8", (ht >= 0.5) & (ht < 0.8)),
                 ("ht0.8-1", (ht >= 0.8) & (ht < 1.0)),
                 ("ht1-1.5", (ht >= 1.0) & (ht < 1.5)),
                 ("ht1.5-3", (ht >= 1.5) & (ht < 3.0)),
                 ("ht>=3", ht >= 3.0),
                 ("top1match", ref["top1match_base"].astype(bool)),
                 ("top1mismatch", ~ref["top1match_base"].astype(bool))]
        if set_name == "evalset":
            meta = [json.loads(l) for l in open(task / "rollouts_evalset.jsonl")]
            traj = ref["traj"]
            for bench in BENCHES:
                mask = np.zeros(len(traj), dtype=bool)
                for ti, r in enumerate(meta):
                    if r.get("bench") == bench:
                        mask |= traj == ti
                bands.append((f"bench={bench}", mask))

        lines += ["### 分层（每臂两列 = RKL 通道 / FKL 通道 降幅）", "",
                  "| 分层 | n | " + " | ".join(
                      f"{arm} RKL | {arm} FKL" for arm, _, _ in arms) + " |",
                  "|---|---:|" + "---:|---:|" * len(arms)]
        for label, mask in bands:
            cells = []
            for arm, _, npz in arms:
                r = reductions(npz, mask)
                cells += ["—" if r is None else f"{r[2]:+.1%}",
                          "—" if r is None else f"{r[3]:+.1%}"]
            lines.append(f"| {label} | {int(np.asarray(mask).sum())} | "
                         + " | ".join(cells) + " |")
        lines.append("")

    out = task / "eval" / "REPORT_zh.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
