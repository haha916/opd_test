#!/usr/bin/env python
"""Split the two dynamic-entropy arms' *base-step* selection by support overlap.

The 200-step arms recompute their mask from the current student at every step,
so their per-position masks were never saved.  At step 1 both arms start from
the same base student; this script reconstructs that step-1 selection exactly
from saved artifacts:

  * base student / teacher probabilities on the union of their top-60 tokens
    (``outputs/long_run_20261112/rkl/step_0001.npz``, recorded before the first
    optimizer step, all 64 trajectories);
  * base H_S / H_T per position
    (``outputs/allrkl_ckpt_20261114/entropy_groups_step200/entropy_groups.npz``).

Support-overlap definition follows the 2026-11-11 analysis (the user's
definition): with tau=1%, S={p_S>tau}, T={p_T>tau},

    jaccard          = |S n T| / |S u T|
    teacher_coverage = |S n T| / |T|        (count coverage)
    mass_coverage    = sum_{v in T} p_S(v)  (mass coverage)

The union top-60 covers >99.9% of the probability mass at every position, so
the 1% support sets are captured exactly.

Outputs ``base_support_arrays.npz`` (per-position arrays), ``analysis.json``
and ``REPORT_zh.md`` under ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LONG_STEP1 = REPO_ROOT / "outputs/long_run_20261112/rkl/step_0001.npz"
ENTROPY_GROUPS = (REPO_ROOT / "outputs/allrkl_ckpt_20261114/"
                  "entropy_groups_step200/entropy_groups.npz")
OUT_DIR = REPO_ROOT / "outputs/entropy_arms_200_20261114/analysis_support_base"
TAU = 0.01
MIN_RKL = 0.01  # same analysis sample as the 2026-11-11 support-overlap study


def support_metrics(z, tau=TAU):
    """Per-position 1% support metrics from union top-k records."""
    ids = z["u_ids"].astype(np.int32)
    valid = ids >= 0
    ps = np.exp(z["u_s_logp"].astype(np.float32)) * valid
    pt = np.exp(z["u_t_logp"].astype(np.float32)) * valid
    S = valid & (ps > tau)
    T = valid & (pt > tau)
    n_s = S.sum(1)
    n_t = T.sum(1)
    inter = (S & T).sum(1)
    union = n_s + n_t - inter
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    cov = inter / np.maximum(n_t, 1)
    prec = inter / np.maximum(n_s, 1)
    mass_cov = (ps * T).sum(1)          # student mass on teacher's 1% tokens
    mass_t = (pt * T).sum(1)            # teacher mass on its own 1% tokens
    return dict(n_s=n_s, n_t=n_t, inter=inter, jac=jac, cov=cov, prec=prec,
                mass_cov=mass_cov, mass_t=mass_t,
                union_mass_s=ps.sum(1), union_mass_t=pt.sum(1))


def align_to_entropy_order(z, metrics):
    """Reorder long-run record blocks (batch order) to entropy-groups order."""
    eg = np.load(ENTROPY_GROUPS)
    key = {(int(t), int(p)): i
           for i, (t, p) in enumerate(zip(eg["traj"], eg["pos"]))}
    order = np.empty(len(eg["traj"]), dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z["traj_indices"], z["lengths"])):
        a = int(z["offsets"][j])
        for q in range(int(rr)):
            order[a + q] = key[(int(pi), q)]
    return {k: v[order] for k, v in metrics.items()}, order


def group_desc(mask, *, rkl, hs, ht, jac, cov, mass_cov, n_t):
    if mask.sum() == 0:
        return {"n": 0}
    return {
        "n": int(mask.sum()),
        "frac": float(mask.mean()),
        "mean_h_s": float(hs[mask].mean()),
        "mean_h_t": float(ht[mask].mean()),
        "mean_dh": float((hs[mask] - ht[mask]).mean()),
        "mean_rkl": float(rkl[mask].mean()),
        "rkl_sum": float(rkl[mask].sum()),
        "mean_jaccard": float(jac[mask].mean()),
        "mean_teacher_coverage": float(cov[mask].mean()),
        "mean_mass_coverage": float(mass_cov[mask].mean()),
        "mean_teacher_support": float(n_t[mask].mean()),
        "share_jaccard_1": float((jac[mask] == 1).mean()),
        "share_jaccard_0": float((jac[mask] == 0).mean()),
        "share_coverage_1": float((cov[mask] == 1).mean()),
        "share_coverage_0": float((cov[mask] == 0).mean()),
        "share_mass_cov_1": float((mass_cov[mask] >= 1).mean()),
        "share_mass_cov_le_half": float((mass_cov[mask] <= 0.5).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-step1", default=str(LONG_STEP1))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--min-rkl", type=float, default=MIN_RKL)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(args.long_step1)
    metrics, _ = align_to_entropy_order(z, support_metrics(z, args.tau))

    eg = np.load(ENTROPY_GROUPS)
    hs0 = eg["h_s_base"]
    ht = eg["h_t"]
    r0 = eg["rkl_base"]
    r1 = eg["rkl_ckpt"]
    g0 = hs0 > ht                    # gt arm's step-1 selection
    g1 = eg["hs_gt_ht_ckpt"]         # direction at all-RKL step200 (reference)

    jac = metrics["jac"]
    cov = metrics["cov"]
    mass_cov = metrics["mass_cov"]
    n_t = metrics["n_t"]

    np.savez_compressed(
        out_dir / "base_support_arrays.npz",
        traj=eg["traj"], pos=eg["pos"],
        n_s=metrics["n_s"], n_t=n_t, inter=metrics["inter"],
        jaccard=jac, teacher_coverage=cov, student_precision=metrics["prec"],
        mass_coverage=mass_cov, teacher_mass=metrics["mass_t"],
        union_mass_s=metrics["union_mass_s"],
        union_mass_t=metrics["union_mass_t"],
        h_s_base=hs0, h_t=ht, rkl_base=r0, rkl_ckpt=r1,
        hs_gt_ht_base=g0, hs_gt_ht_ckpt=g1,
    )

    sample = r0 >= args.min_rkl
    arms = {"dyn": ~g0, "gt": g0}

    def bin_desc(mask, bins):
        out = {}
        for name, bm in bins:
            mm = mask & bm
            out[name] = {
                "n_in_arm": int(mm.sum()),
                "share_of_arm_positions": float(mm.sum() / max(mask.sum(), 1)),
                "rkl_sum": float(r0[mm].sum()),
                "share_of_arm_rkl": float(
                    r0[mm].sum() / max(r0[mask].sum(), 1e-12)),
                "mean_rkl": float(r0[mm].mean()) if mm.sum() else 0.0,
            }
        return out

    mass_bins = [
        ("mass_cov=1", mass_cov >= 1),
        ("mass_cov(0.5,1)", (mass_cov > 0.5) & (mass_cov < 1)),
        ("mass_cov<=0.5", mass_cov <= 0.5),
    ]
    jac_bins = [
        ("jaccard=1", jac == 1),
        ("jaccard_partial", (jac > 0) & (jac < 1)),
        ("jaccard=0", jac == 0),
    ]

    analysis = {
        "definition": {
            "tau": args.tau,
            "min_rkl_for_sample": args.min_rkl,
            "n_positions": int(len(hs0)),
            "union_mass_s_mean": float(metrics["union_mass_s"].mean()),
            "union_mass_t_mean": float(metrics["union_mass_t"].mean()),
            "note": ("step-1 masks of both arms equal the base-student "
                     "selection; step-200 dynamic masks were not recorded"),
        },
        "overall": {
            "mean_teacher_support": float(n_t.mean()),
            "max_teacher_support": int(n_t.max()),
            "mean_student_support": float(metrics["n_s"].mean()),
            "max_student_support": int(metrics["n_s"].max()),
            "mean_jaccard": float(jac.mean()),
            "mean_teacher_coverage": float(cov.mean()),
            "mean_mass_coverage": float(mass_cov.mean()),
            "share_jaccard_1": float((jac == 1).mean()),
            "share_jaccard_0": float((jac == 0).mean()),
            "share_coverage_1": float((cov == 1).mean()),
            "share_coverage_0": float((cov == 0).mean()),
            "share_mass_cov_le_half": float((mass_cov <= 0.5).mean()),
            "rkl_sum": float(r0.sum()),
            "median_rkl": float(np.median(r0)),
            "share_positions_rkl_ge_min": float(sample.mean()),
            "rkl_share_positions_rkl_ge_min": float(
                r0[sample].sum() / r0.sum()),
            "in_sample": {
                "share_jaccard_1": float((jac[sample] == 1).mean()),
                "share_jaccard_partial": float(
                    ((jac[sample] > 0) & (jac[sample] < 1)).mean()),
                "share_jaccard_0": float((jac[sample] == 0).mean()),
                "share_mass_cov_1": float((mass_cov[sample] >= 1).mean()),
                "share_mass_cov_le_half": float(
                    (mass_cov[sample] <= 0.5).mean()),
            },
        },
        "arms_at_base": {},
        "coverage_category_composition": {},
        "hard_core": {},
        "allrkl_step200_reference": {},
    }

    for name, mask in arms.items():
        d = group_desc(mask, rkl=r0, hs=hs0, ht=ht, jac=jac, cov=cov,
                       mass_cov=mass_cov, n_t=n_t)
        d["rkl_share_of_total"] = float(r0[mask].sum() / r0.sum())
        d["by_mass_coverage"] = bin_desc(mask, mass_bins)
        d["by_jaccard"] = bin_desc(mask, jac_bins)
        analysis["arms_at_base"][name] = d

    for label, bm in mass_bins + jac_bins:
        analysis["coverage_category_composition"][label] = {
            "n": int(bm.sum()),
            "frac_of_pool": float(bm.mean()),
            "rkl_share_of_total": float(r0[bm].sum() / r0.sum()),
            "share_selected_by_dyn": float((~g0)[bm].mean()),
            "share_selected_by_gt": float(g0[bm].mean()),
        }

    core = mass_cov <= 0.5
    analysis["hard_core"] = {
        "n": int(core.sum()),
        "frac_of_pool": float(core.mean()),
        "rkl_share_of_total": float(r0[core].sum() / r0.sum()),
        "mean_rkl": float(r0[core].mean()),
        "share_selected_by_gt": float(g0[core].mean()),
        "share_selected_by_dyn": float((~g0)[core].mean()),
        "share_of_gt_arm_positions": float(
            (g0 & core).sum() / max(g0.sum(), 1)),
        "share_of_gt_arm_rkl": float(r0[g0 & core].sum()
                                     / max(r0[g0].sum(), 1e-12)),
        "share_of_dyn_arm_positions": float(
            ((~g0) & core).sum() / max((~g0).sum(), 1)),
        "share_of_dyn_arm_rkl": float(r0[(~g0) & core].sum()
                                      / max(r0[~g0].sum(), 1e-12)),
    }

    for label, bm in mass_bins:
        d = {
            "n": int(bm.sum()),
            "rkl_share_base": float(r0[bm].sum() / r0.sum()),
            "mean_rkl_base": float(r0[bm].mean()),
            "mean_rkl_allrkl200": float(r1[bm].mean()),
            "mean_d_rkl": float((r1[bm] - r0[bm]).mean()),
            "relative_rkl_drop": float(
                1 - r1[bm].sum() / max(r0[bm].sum(), 1e-12)),
            "share_gt_base": float(g0[bm].mean()),
            "share_gt_allrkl200": float(g1[bm].mean()),
        }
        analysis["allrkl_step200_reference"][label] = d

    with open(out_dir / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    lines = []
    lines.append("# 熵方向两臂的 base 选中位置 × 教师高概率 token 覆盖度\n")
    lines.append(
        "数据：`outputs/long_run_20261112/rkl/step_0001.npz`（第一次 "
        "optimizer step 之前的 base 学生，64 条固定轨迹、86,803 个 response "
        "位置，学生/教师在各自 top-60 并集上的概率）与 "
        "`outputs/allrkl_ckpt_20261114/entropy_groups_step200/"
        "entropy_groups.npz`（每位置 H_S/H_T/RKL）。"
        f"support 阈值 τ={args.tau:.0%}，"
        "`J=|S∩T|/|S∪T|`，计数覆盖率 `|S∩T|/|T|`，"
        "质量覆盖率 `Σ_{v∈T} p_S(v)`。并集覆盖的概率质量均值 "
        f"{metrics['union_mass_t'].mean():.4f}（教师）/ "
        f"{metrics['union_mass_s'].mean():.4f}（学生），1% support 可精确还原。\n")
    o = analysis["overall"]
    lines.append(
        f"- 总体：教师 1% support 平均只有 {o['mean_teacher_support']:.2f} 个 "
        f"token（最大 {o['max_teacher_support']}）；J=1 占 "
        f"{o['share_jaccard_1']:.1%}，J=0 占 {o['share_jaccard_0']:.1%}；"
        f"mass coverage ≤0.5 占 {o['share_mass_cov_le_half']:.1%}。\n"
        f"- 与 2026-11-11 口径的可比性：限制在 base RKL≥{args.min_rkl:g} 的 "
        f"{o['share_positions_rkl_ge_min']:.1%} 位置上（承载 "
        f"{o['rkl_share_positions_rkl_ge_min']:.1%} 的 RKL），"
        f"J=0 占 {o['in_sample']['share_jaccard_0']:.2%}，"
        "与旧分析的 1.05% 一致。\n")
    lines.append("\n## 两臂在 base 的选中集\n")
    lines.append("| 臂 | n | 占池 | RKL 份额 | 平均 RKL | J=1 | J=0 | 计数覆盖=1 | mass≤0.5 |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for name in ("dyn", "gt"):
        d = analysis["arms_at_base"][name]
        lines.append(
            f"| {name} (H_S{'>' if name == 'gt' else '<'}H_T) | {d['n']} | "
            f"{d['frac']:.1%} | {d['rkl_share_of_total']:.1%} | "
            f"{d['mean_rkl']:.4f} | {d['share_jaccard_1']:.1%} | "
            f"{d['share_jaccard_0']:.1%} | "
            f"{d['share_coverage_1']:.1%} | "
            f"{d['share_mass_cov_le_half']:.1%} |\n")
    lines.append(
        "\n- 计数覆盖与质量覆盖给出**相反**的臂比较：dyn 选中位置的计数覆盖率更低"
        f"（覆盖=1 仅 {analysis['arms_at_base']['dyn']['share_coverage_1']:.1%}）"
        "因为教师更平、1% support 更大；但学生质量覆盖率更高"
        f"（{analysis['arms_at_base']['dyn']['mean_mass_coverage']:.3f} vs gt "
        f"{analysis['arms_at_base']['gt']['mean_mass_coverage']:.3f}）。\n")
    hc = analysis["hard_core"]
    lines.append(
        f"- 低质量覆盖核心（mass coverage≤0.5）：{hc['n']} 个位置"
        f"（{hc['frac_of_pool']:.1%}），承载 {hc['rkl_share_of_total']:.1%} 的 "
        f"base RKL（平均 {hc['mean_rkl']:.2f}）；其中 {hc['share_selected_by_gt']:.1%} "
        "被 gt 臂选中。它们只占 gt 臂位置的 "
        f"{hc['share_of_gt_arm_positions']:.1%}，却贡献 gt 臂 RKL 的 "
        f"{hc['share_of_gt_arm_rkl']:.1%}；在 dyn 臂中对应为 "
        f"{hc['share_of_dyn_arm_positions']:.1%} / "
        f"{hc['share_of_dyn_arm_rkl']:.1%}。\n")
    lines.append("\n### 臂内按质量覆盖度拆分\n")
    lines.append("| 臂 | 类别 | 位置数 | 占臂位置 | 占臂 RKL | 平均 RKL |\n")
    lines.append("|---|---|---:|---:|---:|---:|\n")
    for name in ("dyn", "gt"):
        for label, _ in mass_bins:
            b = analysis["arms_at_base"][name]["by_mass_coverage"][label]
            lines.append(
                f"| {name} | {label} | {b['n_in_arm']} | "
                f"{b['share_of_arm_positions']:.1%} | "
                f"{b['share_of_arm_rkl']:.1%} | {b['mean_rkl']:.3f} |\n")
    lines.append("\n### 臂内按 Jaccard 拆分\n")
    lines.append("| 臂 | 类别 | 位置数 | 占臂位置 | 占臂 RKL | 平均 RKL |\n")
    lines.append("|---|---|---:|---:|---:|---:|\n")
    for name in ("dyn", "gt"):
        for label, _ in jac_bins:
            b = analysis["arms_at_base"][name]["by_jaccard"][label]
            lines.append(
                f"| {name} | {label} | {b['n_in_arm']} | "
                f"{b['share_of_arm_positions']:.1%} | "
                f"{b['share_of_arm_rkl']:.1%} | {b['mean_rkl']:.3f} |\n")
    lines.append(
        "\n## 参考：all-RKL step200 上的修复动态（不是两臂检查点）\n")
    lines.append("| 质量覆盖度 | n | base RKL 份额 | base 均值 | step200 均值 | dRKL | 相对降幅 | base 时 gt 占比 | step200 时 gt 占比 |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for label, _ in mass_bins:
        d = analysis["allrkl_step200_reference"][label]
        lines.append(
            f"| {label} | {d['n']} | {d['rkl_share_base']:.1%} | "
            f"{d['mean_rkl_base']:.3f} | {d['mean_rkl_allrkl200']:.3f} | "
            f"{d['mean_d_rkl']:+.3f} | {d['relative_rkl_drop']:.1%} | "
            f"{d['share_gt_base']:.1%} | {d['share_gt_allrkl200']:.1%} |\n")
    lines.append(
        "\n低质量覆盖位置 RKL 降幅最大但绝对值仍最高，高覆盖位置本来就没有可修的"
        " RKL；这与 2026-11-11 的 support-overlap 修复速度结论一致。\n")
    lines.append(
        "\n## 限制\n\n"
        "200 步两臂的掩码是每步用当前学生重算且未落盘；上表是两臂在 step 1"
        "（共同 base 学生）的选中集。step200 的掩码占比已收缩到 dyn 21.9% / "
        "gt 37.0%，精确的 step200 覆盖度拆分需要在这两个检查点上重放一次 "
        "forward（当前机器为无卡模式，无法执行）。\n")
    (out_dir / "REPORT_zh.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines))
    print(f"\nwrote {out_dir}/REPORT_zh.md, analysis.json, base_support_arrays.npz")


if __name__ == "__main__":
    main()
