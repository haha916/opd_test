#!/usr/bin/env python
"""Record fixed positions for high-KL x mid-student-entropy x low-teacher-entropy.

Source: the full-RKL 500-step run on the 64 fixed trajectories
(``outputs/long_run_20261112/rkl``).  At base (step 1) each position has

    RKL1, H_S, H_T   (computed from the union top-60 record)

and at step 500 its RKL500, so dR = RKL1 - RKL500.  The primary mask is

    kl1_hs02_12_ht02:  RKL1 >= 1  &  0.2 <= H_S < 1.2  &  H_T < 0.2

which the 2026-11-15 analysis found to be 1.8% of positions but 28.3% of the
absolute KL drop (median dR 1.71, relative 87%).  Three looser variants are
stored in the same npz for ablations.

Output is directly consumable by
``scripts/analysis/train_fixed_pool_position_mask.py`` via
``--positions-npz ... --flag ...``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "outputs/long_run_20261112/rkl"
OUT_DIR = REPO_ROOT / "outputs/fixed_positions_20261115"


def load_union(path):
    z = np.load(path)
    ids = z["u_ids"].astype(np.int32)
    valid = ids >= 0
    sp = z["u_s_logp"].astype(np.float32)
    tp = z["u_t_logp"].astype(np.float32)
    ps = np.exp(sp) * valid
    pt = np.exp(tp) * valid
    rkl = (ps * (sp - tp)).sum(1)
    h_s = -(ps * np.log(np.maximum(ps, 1e-12))).sum(1)
    h_t = -(pt * np.log(np.maximum(pt, 1e-12))).sum(1)
    return z, ids, valid, ps, pt, rkl, h_s, h_t


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0, ids0, v0, ps0, pt0, r0, hs, ht = load_union(
        RUN_DIR / "step_0001.npz")
    n = len(r0)
    base_off = np.zeros(64, dtype=np.int64)
    base_len = np.zeros(64, dtype=np.int64)
    for j, (pi, rr) in enumerate(zip(z0["traj_indices"], z0["lengths"])):
        base_off[int(pi)] = int(z0["offsets"][j])
        base_len[int(pi)] = int(rr)

    z5, ids5, v5, ps5, pt5, r5, _, _ = load_union(
        RUN_DIR / "step_0500.npz")
    r5c = np.empty_like(r5)
    for j, (pi, rr) in enumerate(zip(z5["traj_indices"], z5["lengths"])):
        a = int(z5["offsets"][j])
        c = base_off[int(pi)]
        r5c[c:c + int(rr)] = r5[a:a + int(rr)]
    dr = r0 - r5c

    traj = np.concatenate(
        [np.full(int(rr), int(pi), dtype=np.int32)
         for pi, rr in zip(z0["traj_indices"], z0["lengths"])])
    pos = np.concatenate(
        [np.arange(int(rr), dtype=np.int32) for rr in z0["lengths"]])
    assert len(traj) == n and len(pos) == n

    rows = np.arange(n)
    s_idx = ps0.argmax(1)
    t_idx = pt0.argmax(1)
    s1_id = ids0[rows, s_idx]
    t1_id = ids0[rows, t_idx]
    s0 = ps0[rows, t_idx]          # student prob on teacher top1
    q_t = pt0[rows, t_idx]         # teacher top1 prob

    primary = (r0 >= 1.0) & (hs >= 0.2) & (hs < 1.2) & (ht < 0.2)
    flags = {
        "kl1_hs02_12_ht02": primary,
        "kl03_hs02_12_ht02": (r0 >= 0.3) & (hs >= 0.2) & (hs < 1.2) & (ht < 0.2),
        "kl1_hs02_12_ht06": (r0 >= 1.0) & (hs >= 0.2) & (hs < 1.2) & (ht < 0.6),
        "kl1_hs01_15_ht02": (r0 >= 1.0) & (hs >= 0.1) & (hs < 1.5) & (ht < 0.2),
        "kl1_hs02_12_ht02_s0gt1": primary & (s0 > 0.01),
        "kl1_hs02_12_ht02_s0gt5": primary & (s0 > 0.05),
        # Subsets split by whether the student's own top1 is the teacher's
        # top1 ("same") or the teacher peak is covered but the student still
        # prefers another token ("diff").
        "kl1_hs02_12_ht02_same_top1": primary & (s1_id == t1_id),
        "kl1_hs02_12_ht02_diff_top1":
            primary & (s1_id != t1_id) & (s0 > 0.01),
        "kl1_hs02_12_ht02_uncov": primary & (s0 <= 0.01),
    }
    # Same-size random control, stratified by trajectory (same per-traj counts
    # as the primary mask) so only "which positions" differs, not mask size.
    rng = np.random.default_rng(0)
    rand = np.zeros(n, dtype=bool)
    for pi in range(64):
        a = int(base_off[pi])
        b = a + int(base_len[pi])
        c = int(primary[a:b].sum())
        idx = rng.choice(b - a, size=c, replace=False)
        rand[a + idx] = True
    flags["rand_same_size_1585"] = rand

    np.savez_compressed(
        OUT_DIR / "kl_hs_ht_positions.npz",
        traj=traj, pos=pos,
        rkl1=r0.astype(np.float32), h_s=hs.astype(np.float32),
        h_t=ht.astype(np.float32), dr=dr.astype(np.float32),
        s0=s0.astype(np.float32), q_t=q_t.astype(np.float32),
        student_top1_is_teacher_top1=(s1_id == t1_id),
        **{k: v for k, v in flags.items()})

    S = (ps0 > 0.01) & v0
    T = (pt0 > 0.01) & v0
    n_s = S.sum(1)
    n_t = T.sum(1)
    inter = (S & T).sum(1)
    union = n_s + n_t - inter
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    cov = inter / np.maximum(n_t, 1)
    summary = {
        "source": "outputs/long_run_20261112/rkl (step_0001/step_0500)",
        "n_positions": int(n),
        "n_trajectories": 64,
        "total_dr": float(dr.sum()),
        "primary_structure": {
            "q_t_median": float(np.median(q_t[primary])),
            "share_q_t_ge_0.9": float((q_t[primary] >= 0.9).mean()),
            "s0_median": float(np.median(s0[primary])),
            "share_student_supports_teacher_top1_s0_gt_1pct":
                float((s0[primary] > 0.01).mean()),
            "share_student_supports_teacher_top1_s0_gt_5pct":
                float((s0[primary] > 0.05).mean()),
            "share_student_top1_is_teacher_top1":
                float((s1_id[primary] == t1_id[primary]).mean()),
            "share_student_top1_diff_but_s0_gt_1pct":
                float(((s1_id[primary] != t1_id[primary]) &
                       (s0[primary] > 0.01)).mean()),
            "share_teacher_top1_not_covered_s0_le_1pct":
                float((s0[primary] <= 0.01).mean()),
            "share_jaccard_1": float((jac[primary] >= 1 - 1e-12).mean()),
            "share_jaccard_partial":
                float(((jac[primary] > 0) & (jac[primary] < 1)).mean()),
            "share_jaccard_0": float((jac[primary] == 0).mean()),
            "mean_teacher_support": float(n_t[primary].mean()),
            "mean_student_support": float(n_s[primary].mean()),
            "mean_teacher_coverage": float(cov[primary].mean()),
        },
        "flags": {},
    }
    for name, mask in flags.items():
        cnt = np.array([
            int(mask[int(base_off[pi]):int(base_off[pi] + base_len[pi])].sum())
            for pi in range(64)])
        rel = 1 - r5c[mask] / np.maximum(r0[mask], 1e-12)
        summary["flags"][name] = {
            "n": int(mask.sum()),
            "frac_positions": float(mask.mean()),
            "trajectories_with_mask": int((cnt > 0).sum()),
            "per_traj_min": int(cnt.min()),
            "per_traj_median": float(np.median(cnt)),
            "per_traj_max": int(cnt.max()),
            "share_total_dr": float(dr[mask].sum() / dr.sum()),
            "median_rkl1": float(np.median(r0[mask])),
            "median_dr": float(np.median(dr[mask])),
            "median_relative_drop": float(np.median(rel)),
            "median_h_s": float(np.median(hs[mask])),
            "median_h_t": float(np.median(ht[mask])),
        }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# 固定位置：高 KL × 中等学生熵 × 低教师熵\n\n",
        f"来源：`{RUN_DIR}`（full-RKL 500 步，step 1 / step 500）。"
        "RKL1、H_S、H_T 在 base 计算；dR=RKL1−RKL500。\n\n",
        "| flag | 条件 | 位置数 | 占池 | 覆盖轨迹 | 每条轨迹 min/med/max | 占总 dR | dR 中位 | 相对降幅 |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    cond = {
        "kl1_hs02_12_ht02": "RKL1≥1, H_S∈[0.2,1.2), H_T<0.2（主）",
        "kl03_hs02_12_ht02": "RKL1≥0.3, H_S∈[0.2,1.2), H_T<0.2",
        "kl1_hs02_12_ht06": "RKL1≥1, H_S∈[0.2,1.2), H_T<0.6",
        "kl1_hs01_15_ht02": "RKL1≥1, H_S∈[0.1,1.5), H_T<0.2",
        "kl1_hs02_12_ht02_s0gt1": "主 + s0>1%（教师 top1 被学生包含）",
        "kl1_hs02_12_ht02_s0gt5": "主 + s0>5%",
        "kl1_hs02_12_ht02_same_top1": "主 + 学生 top1 = 教师 top1",
        "kl1_hs02_12_ht02_diff_top1": "主 + 教师 top1 被包含但学生 top1 不同",
        "kl1_hs02_12_ht02_uncov": "主 + 教师 top1 未被包含（s0≤1%）",
        "rand_same_size_1585": "同规模随机对照（按轨迹分层，seed 0）",
    }
    for name, d in summary["flags"].items():
        lines.append(
            f"| {name} | {cond[name]} | {d['n']} | {d['frac_positions']:.2%} | "
            f"{d['trajectories_with_mask']}/64 | "
            f"{d['per_traj_min']}/{d['per_traj_median']:.0f}/{d['per_traj_max']} | "
            f"{d['share_total_dr']:.1%} | {d['median_dr']:.3f} | "
            f"{d['median_relative_drop']:.1%} |\n")
    ps = summary["primary_structure"]
    lines.append(
        "\n## 主 set 的结构：教师尖峰是否被学生包含\n\n"
        f"- 教师 top1 置信度 qT 中位 {ps['q_t_median']:.4f}，"
        f"qT≥0.9 占 {ps['share_q_t_ge_0.9']:.1%}（教师都很尖）。\n"
        f"- 学生给教师 top1 的概率 s0 中位 {ps['s0_median']:.4f}；"
        f"s0>1% 占 {ps['share_student_supports_teacher_top1_s0_gt_1pct']:.1%}，"
        f"s0>5% 占 {ps['share_student_supports_teacher_top1_s0_gt_5pct']:.1%}。\n"
        f"- 学生 top1 就是教师 top1：{ps['share_student_top1_is_teacher_top1']:.1%}；"
        f"学生 top1 不同但教师 top1 被包含："
        f"{ps['share_student_top1_diff_but_s0_gt_1pct']:.1%}；"
        f"教师 top1 未被包含（s0≤1%）："
        f"{ps['share_teacher_top1_not_covered_s0_le_1pct']:.1%}。\n"
        f"- 1% support：J=1 {ps['share_jaccard_1']:.1%}，"
        f"部分重合 {ps['share_jaccard_partial']:.1%}，"
        f"J=0 {ps['share_jaccard_0']:.1%}；"
        f"教师 1% support 平均 {ps['mean_teacher_support']:.2f} 个 token，"
        f"学生 {ps['mean_student_support']:.2f} 个，"
        f"教师 support 覆盖率均值 {ps['mean_teacher_coverage']:.3f}。\n"
        "所以主 set 绝大多数是“教师尖峰在学生的支撑集内，但学生分布更宽/"
        "未必以它为 top1”的位置；只有约 2.5% 是教师尖峰完全没被学生包含。\n")
    lines.append(
        "\n## 训练命令（200 步，固定位置）\n\n"
        "```bash\n"
        "PY=/root/miniconda3/envs/verl_opd/bin/python\n"
        "S=scripts/analysis/train_fixed_pool_position_mask.py\n"
        "$PY $S \\\n"
        "  --positions-npz outputs/fixed_positions_20261115/kl_hs_ht_positions.npz \\\n"
        "  --flag kl1_hs02_12_ht02 --steps 200 \\\n"
        "  --out-dir outputs/fixed_positions_20261115/kl1_hs02_12_ht02\n"
        "```\n\n"
        "评测沿用固定协议：aime24/aime25/amc23，n=4，32k，非 thinking，"
        "base tokenizer（`scripts/eval/eval_ckpt_bench.py --tokenizer-path "
        "/root/autodl-tmp/models/models/Qwen3-1.7B`）。\n")
    (OUT_DIR / "README_zh.md").write_text("".join(lines), encoding="utf-8")
    print("".join(lines))
    print(f"\nwrote {OUT_DIR}/kl_hs_ht_positions.npz, summary.json, README_zh.md")


if __name__ == "__main__":
    main()
