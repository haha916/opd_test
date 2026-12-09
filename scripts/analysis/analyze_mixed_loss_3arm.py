#!/usr/bin/env python
"""Analyse the mixed-loss 3-arm run (2026-12-02).

The three arms share the same 760 positions (380 HL + 380 LH, fixed subsample
of ``bal_joint4``); only the per-position FKL/RKL assignment differs:

  benefit : HL -> RKL , LH -> FKL
  reverse : HL -> FKL , LH -> RKL
  half    : within each quadrant, a random half uses FKL

For every evaluation set (pool / heldout repl64 / teacher trajectories) the
script reports:

  * per-arm Delta = KL(base) - KL(arm) for RKL, FKL and total (RKL+FKL);
  * paired contrasts benefit-reverse, benefit-half, half-reverse, with
    cluster-bootstrap 95% CIs (trajectory for pool/heldout, row for teacher);
  * retention of the single-arm gains: the same-position Delta of each mixed
    arm divided by the joint4 single-loss arm on the same quadrant
    (hl_rkl/hl_fkl for HL, lh_rkl/lh_fkl for LH).

Subsets:
  * pool: the 760 training positions, the 380 HL / 380 LH halves, and all
    other pool positions;
  * heldout / teacher: all positions and the full-vocab entropy quadrants
    HH / HL / LH / LL.

Example:
  python -I scripts/analysis/analyze_mixed_loss_3arm.py \
    --root outputs/mixed_loss_3arm_20261202 \
    --task-dir tasks/mixed_loss_3arm_20261202 \
    --joint4-root outputs/bal_joint4_20261129 \
    --out-dir outputs/mixed_loss_3arm_20261202/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ["benefit", "reverse", "half", "double_fkl",
        "lh_rule", "lh_rule_rev"]
REF_QUAD_ARMS = {
    "HL": {"rkl": "hl_rkl", "fkl": "hl_fkl"},
    "LH": {"rkl": "lh_rkl", "fkl": "lh_fkl"},
}
METRICS = ["rkl", "fkl", "total"]
QUAD_NAMES = ["HH", "HL", "LH", "LL"]
QUAD_CODE = {"LL": 0, "LH": 1, "HL": 2, "HH": 3}
BOOT_B = 2000
BOOT_SEED = 0


def log(msg):
    print(msg, flush=True)


def load_npz(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def quad_codes(hs, ht, thresh=1.0):
    """Codes follow QUAD_CODE: LL=0, LH=1 (student low/teacher high), HL=2, HH=3."""
    sh = hs > thresh
    th = ht > thresh
    codes = np.zeros(len(hs), dtype=np.int8)
    codes[sh & ~th] = QUAD_CODE["HL"]
    codes[~sh & th] = QUAD_CODE["LH"]
    codes[sh & th] = QUAD_CODE["HH"]
    return codes


def boot_mean(v, cluster, b=BOOT_B, seed=BOOT_SEED):
    uniq, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=v.astype(np.float64),
                       minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(b, len(uniq)))
    means = sums[draw].sum(1) / np.maximum(cnts[draw].sum(1), 1.0)
    mean = float(sums.sum() / max(cnts.sum(), 1.0))
    lo, hi = np.quantile(means, [0.025, 0.975])
    # cluster-level sign: fraction of clusters whose mean is positive
    cl_mean = sums / np.maximum(cnts, 1.0)
    return mean, float(lo), float(hi), float((cl_mean > 0).mean())


def metric_values(d, arm, metric):
    if metric == "rkl":
        return d[f"rkl_{arm}"].astype(np.float64)
    if metric == "fkl":
        return d[f"fkl_{arm}"].astype(np.float64)
    if metric == "total":
        return (d[f"rkl_{arm}"] + d[f"fkl_{arm}"]).astype(np.float64)
    raise ValueError(metric)


def delta_values(d, arm, metric):
    return metric_values(d, "base", metric) - metric_values(d, arm, metric)


def fmt(x, nd=4):
    return f"{x:+.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--joint4-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-arms", nargs="*", default=[],
                    help="additional arm names (e.g. lh_rand_s1 ...) whose "
                         "merged eval arrays live in --root/eval; each must "
                         "also appear in --task-dir/config.json arms")
    args = ap.parse_args()
    if args.extra_arms:
        new = [a for a in args.extra_arms if a not in ARMS]
        ARMS.extend(new)
        log(f"extra arms appended: {new}")

    root = Path(args.root)
    task = Path(args.task_dir)
    joint4 = Path(args.joint4_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pos = load_npz(task / "positions_mixed.npz")
    cfg = json.load(open(task / "config.json"))
    common = pos["mix_common_760"].astype(bool)
    hl = pos["mix_hl_380"].astype(bool)
    lh = pos["mix_lh_380"].astype(bool)
    assert int(common.sum()) == 760 and int(hl.sum()) == 380

    datasets = {}

    # ---------------- pool: align the mixed flags to the eval order ----------
    pool = load_npz(root / "eval/pool_position_kl.npz")
    pool_ref = load_npz(joint4 / "eval/pool_position_kl.npz")
    if not (np.array_equal(pool["traj"], pool_ref["traj"])
            and np.array_equal(pool["pos"], pool_ref["pos"])):
        raise SystemExit("pool eval order differs between mixed and joint4")
    pool_subsets = {
        "train760": common,
        "train_HL380": hl,
        "train_LH380": lh,
        "pool_other": ~common,
    }
    # original high-KL quadrant flags for the pool (top-60 union entropy)
    for q in QUAD_NAMES:
        pool_subsets[f"pool_orig_{q}"] = pos[f"orig_{q}"].astype(bool)
    pool_subsets["pool_unassigned"] = pos["rkl1"] <= 0.2
    datasets["pool"] = {
        "eval": pool, "ref": pool_ref, "cluster": pool["traj"],
        "subsets": pool_subsets,
    }

    # ---------------- heldout ------------------------------------------------
    hold = load_npz(root / "eval/holdout_position_kl.npz")
    hold_ref = load_npz(joint4 / "eval/holdout_position_kl.npz")
    if not (np.array_equal(hold["traj"], hold_ref["traj"])
            and np.array_equal(hold["pos"], hold_ref["pos"])):
        raise SystemExit("heldout eval order differs between mixed and joint4")
    codes = quad_codes(hold["hs_base"], hold["ht_base"])
    hold_subsets = {"all": np.ones(len(codes), bool)}
    for q in QUAD_NAMES:
        hold_subsets[q] = codes == QUAD_CODE[q]
    datasets["heldout"] = {
        "eval": hold, "ref": hold_ref, "cluster": hold["traj"],
        "subsets": hold_subsets,
    }

    # ---------------- teacher ------------------------------------------------
    teach = load_npz(root / "eval/teacher_position_kl.npz")
    teach_ref = load_npz(joint4 / "eval/teacher_position_kl.npz")
    if not (np.array_equal(teach["row"], teach_ref["row"])
            and np.array_equal(teach["pos"], teach_ref["pos"])):
        raise SystemExit("teacher eval order differs between mixed and joint4")
    tcode = quad_codes(teach["hs_base"], teach["ht_base"])
    teach_subsets = {"all": np.ones(len(tcode), bool)}
    for q in QUAD_NAMES:
        teach_subsets[q] = tcode == QUAD_CODE[q]
    datasets["teacher"] = {
        "eval": teach, "ref": teach_ref, "cluster": teach["row"],
        "subsets": teach_subsets,
    }

    # ---------------- per-arm table ------------------------------------------
    overall_rows = []
    for ds_name, ds in datasets.items():
        for sub_name, mask in ds["subsets"].items():
            n = int(mask.sum())
            if n == 0:
                continue
            for arm in ARMS:
                for metric in METRICS:
                    b = metric_values(ds["eval"], "base", metric)[mask]
                    a = metric_values(ds["eval"], arm, metric)[mask]
                    dlt = b - a
                    overall_rows.append({
                        "dataset": ds_name, "subset": sub_name, "arm": arm,
                        "metric": metric, "n": n,
                        "base_mean": float(b.mean()),
                        "arm_mean": float(a.mean()),
                        "delta": float(dlt.mean()),
                        "delta_rel": float(dlt.mean() / b.mean())
                        if b.mean() > 0 else float("nan"),
                        "improve_frac": float((dlt > 0).mean()),
                    })

    # ---------------- paired contrasts --------------------------------------
    contrast_rows = []
    contrasts = [("benefit", "reverse"), ("benefit", "half"),
                 ("half", "reverse"),
                 ("double_fkl", "benefit"), ("double_fkl", "reverse"),
                 ("double_fkl", "half"),
                 ("lh_rule", "lh_rule_rev"),
                 ("lh_rule", "double_fkl"), ("lh_rule", "reverse"),
                 ("lh_rule_rev", "double_fkl")]
    for ds_name, ds in datasets.items():
        for sub_name, mask in ds["subsets"].items():
            n = int(mask.sum())
            if n == 0:
                continue
            cluster = ds["cluster"][mask]
            for arm_a, arm_b in contrasts:
                for metric in METRICS:
                    da = delta_values(ds["eval"], arm_a, metric)[mask]
                    db = delta_values(ds["eval"], arm_b, metric)[mask]
                    v = da - db
                    mean, lo, hi, cl_sign = boot_mean(v, cluster)
                    contrast_rows.append({
                        "dataset": ds_name, "subset": sub_name,
                        "contrast": f"{arm_a}-{arm_b}", "metric": metric,
                        "n": n, "mean_diff": mean, "ci_lo": lo,
                        "ci_hi": hi, "frac_pos": float((v > 0).mean()),
                        "cluster_frac_pos": cl_sign,
                    })

    # ---------------- quadrant contribution decomposition -------------------
    # A near-zero overall contrast can hide offsetting quadrant contributions.
    # contrib_q = mean_diff_q * n_q / n_total, so contributions sum to the
    # overall per-position mean difference.
    decomp_rows = []
    partitions = {}
    for ds_name, ds in datasets.items():
        if ds_name == "pool":
            m_hl = pos["mix_hl_380"].astype(bool)
            m_lh = pos["mix_lh_380"].astype(bool)
            partitions[ds_name] = [
                ("train_HL380", m_hl), ("train_LH380", m_lh),
                ("pool_other", ~(m_hl | m_lh))]
        else:
            codes = quad_codes(ds["eval"]["hs_base"], ds["eval"]["ht_base"])
            partitions[ds_name] = [(q, codes == QUAD_CODE[q])
                                   for q in QUAD_NAMES]
    for ds_name, parts in partitions.items():
        n_total = sum(int(m.sum()) for _, m in parts)
        for arm_a, arm_b in contrasts:
            for metric in METRICS:
                da = delta_values(datasets[ds_name]["eval"], arm_a, metric)
                db = delta_values(datasets[ds_name]["eval"], arm_b, metric)
                v = da - db
                total = float(v.mean())
                for sub, m in parts:
                    decomp_rows.append({
                        "dataset": ds_name, "contrast": f"{arm_a}-{arm_b}",
                        "metric": metric, "subset": sub, "n": int(m.sum()),
                        "mean_diff": float(v[m].mean()),
                        "contrib": float(v[m].mean() * m.sum() / n_total),
                        "overall_mean_diff": total,
                    })

    # ---------------- direction-contrast retention --------------------------
    # The mixed-arm net direction difference vs the single-arm net difference
    # on the same quadrant positions.  HL: FKL advantage; LH: FKL advantage.
    direction_retention_rows = []
    dir_specs = [
        ("pool", "train_HL380", "HL", "reverse", "benefit",
         "hl_fkl", "hl_rkl"),
        ("heldout", "HL", "HL", "reverse", "benefit", "hl_fkl", "hl_rkl"),
        ("teacher", "HL", "HL", "reverse", "benefit", "hl_fkl", "hl_rkl"),
        ("pool", "train_LH380", "LH", "benefit", "reverse",
         "lh_fkl", "lh_rkl"),
        ("heldout", "LH", "LH", "benefit", "reverse", "lh_fkl", "lh_rkl"),
        ("teacher", "LH", "LH", "benefit", "reverse", "lh_fkl", "lh_rkl"),
    ]
    for ds_name, sub, q, mix_fkl, mix_rkl, ref_fkl, ref_rkl in dir_specs:
        mask = datasets[ds_name]["subsets"][sub]
        de = datasets[ds_name]["eval"]
        dr = datasets[ds_name]["ref"]
        mix_diff = (delta_values(de, mix_fkl, "total")[mask].mean()
                    - delta_values(de, mix_rkl, "total")[mask].mean())
        ref_diff = (delta_values(dr, ref_fkl, "total")[mask].mean()
                    - delta_values(dr, ref_rkl, "total")[mask].mean())
        direction_retention_rows.append({
            "dataset": ds_name, "subset": sub, "quadrant": q,
            "mixed_pair": f"{mix_fkl}-{mix_rkl}",
            "ref_pair": f"{ref_fkl}-{ref_rkl}",
            "mixed_diff": float(mix_diff), "ref_diff": float(ref_diff),
            "ratio": float(mix_diff / ref_diff) if ref_diff != 0 else float("nan"),
            "sign_flip": bool(mix_diff * ref_diff < 0),
        })

    # ---------------- retention vs single-loss arms -------------------------
    # For each quadrant, compare the mixed arm's per-position Delta with the
    # joint4 single-loss arm of the same metric on the same positions.
    retention_rows = []

    def add_retention(ds_name, sub_name, mask, mixed_arm, metric, ref_arm):
        de = datasets[ds_name]["eval"]
        dr = datasets[ds_name]["ref"]
        dm = delta_values(de, mixed_arm, metric)[mask].mean()
        rr = delta_values(dr, ref_arm, metric)[mask].mean()
        retention_rows.append({
            "dataset": ds_name, "subset": sub_name, "mixed_arm": mixed_arm,
            "metric": metric, "ref_arm": ref_arm, "n": int(mask.sum()),
            "mixed_delta": float(dm), "ref_delta": float(rr),
            "ratio": float(dm / rr) if rr != 0 else float("nan"),
        })

    retention_specs = [
        ("pool", "train_HL380", "HL"),
        ("heldout", "HL", "HL"),
        ("teacher", "HL", "HL"),
        ("pool", "train_LH380", "LH"),
        ("heldout", "LH", "LH"),
        ("teacher", "LH", "LH"),
    ]
    for ds_name, sub_name, q in retention_specs:
        mask = datasets[ds_name]["subsets"][sub_name]
        refs = REF_QUAD_ARMS[q]
        for arm in ARMS:
            for metric in ("rkl", "fkl"):
                add_retention(ds_name, sub_name, mask, arm, metric,
                              refs[metric])
                other = "fkl" if metric == "rkl" else "rkl"
                add_retention(ds_name, sub_name, mask, arm, metric,
                              refs[other])

    # ---------------- training loss scale -----------------------------------
    # The three assignments put RKL/FKL on positions with different base losses;
    # report the scale so direction effects are not silently confounded with
    # a larger mean loss (= larger gradient scale at the same lr).
    train_metrics = {}
    for arm in ARMS:
        p = root / arm / "train/metrics.jsonl"
        if p.exists():
            recs = [json.loads(line) for line in open(p)]
            train_metrics[arm] = {
                "n_steps": len(recs),
                "step1_loss": float(recs[0]["mean_train_loss_selected"]),
                "last_loss": float(recs[-1]["mean_train_loss_selected"]),
                "mean_loss": float(np.mean(
                    [r["mean_train_loss_selected"] for r in recs])),
                "final_rkl_selected": float(recs[-1]["mean_rkl_selected"]),
                "final_fkl_selected": float(recs[-1]["mean_fkl_selected"]),
                "fkl_frac": float(recs[-1].get("frac_fkl_selected", 0.0)),
            }

    # ---------------- write outputs -----------------------------------------
    def write_csv(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

    write_csv(out / "per_arm.csv", overall_rows,
              ["dataset", "subset", "arm", "metric", "n", "base_mean",
               "arm_mean", "delta", "delta_rel", "improve_frac"])
    write_csv(out / "contrasts.csv", contrast_rows,
              ["dataset", "subset", "contrast", "metric", "n", "mean_diff",
               "ci_lo", "ci_hi", "frac_pos", "cluster_frac_pos"])
    write_csv(out / "retention.csv", retention_rows,
              ["dataset", "subset", "mixed_arm", "metric", "ref_arm", "n",
               "mixed_delta", "ref_delta", "ratio"])
    write_csv(out / "quadrant_contrib.csv", decomp_rows,
              ["dataset", "contrast", "metric", "subset", "n", "mean_diff",
               "contrib", "overall_mean_diff"])
    write_csv(out / "direction_retention.csv", direction_retention_rows,
              ["dataset", "subset", "quadrant", "mixed_pair", "ref_pair",
               "mixed_diff", "ref_diff", "ratio", "sign_flip"])

    def get_overall(ds, sub, arm, metric, field):
        for r in overall_rows:
            if (r["dataset"] == ds and r["subset"] == sub
                    and r["arm"] == arm and r["metric"] == metric):
                return r[field]
        raise KeyError((ds, sub, arm, metric))

    def get_contrast(ds, sub, contrast, metric, field):
        for r in contrast_rows:
            if (r["dataset"] == ds and r["subset"] == sub
                    and r["contrast"] == contrast and r["metric"] == metric):
                return r[field]
        raise KeyError((ds, sub, contrast, metric))

    summary = {
        "design": {
            "positions_npz": str(task / "positions_mixed.npz"),
            "n_common": int(common.sum()),
            "n_hl": int(hl.sum()),
            "n_lh": int(lh.sum()),
            "arms": cfg["arms"],
            "direction_rationale": cfg.get("direction_rationale"),
        },
        "per_arm": overall_rows,
        "contrasts": contrast_rows,
        "retention": retention_rows,
        "quadrant_contrib": decomp_rows,
        "direction_retention": direction_retention_rows,
        "train_metrics": train_metrics,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---------------- markdown report ---------------------------------------
    L = []
    A = L.append
    A(f"# mixed-loss 实验（{len(ARMS)} 臂，2026-12-02）")
    A("")
    A("同一批 **760 个位置**（HL 380 + LH 380，joint4 mask 的固定随机子集）；"
      "各臂只改变每个位置的 loss 分配：")
    A("")
    A("| arm | assignment |")
    A("|---|---|")
    for name, spec in cfg["arms"].items():
        if name in ARMS:
            A(f"| {name} | {spec.get('assignment', '')} |")
    A("")
    A("`double_fkl` 提供两个只改一项的比较：")
    A("- `double_fkl − benefit`：HL 从 RKL 换成 FKL，LH 固定 FKL；")
    A("- `double_fkl − reverse`：LH 从 RKL 换成 FKL，HL 固定 FKL。")
    A("")
    A("`lh_rule` / `lh_rule_rev` 是第二轮：HL 固定 FKL，380 个 LH 按"
      " `p_T(学生 top-1)` 中位数分成 190 高支持 / 190 低支持，两组方向对调。"
      "`lh_rule − lh_rule_rev` 是只改 LH 内部方向、同时固定 HL 的配对比较。")
    A("")
    A("方向依据：joint4 八臂同位置配对结果（teacher 同象限 "
      "cRKL(HL)=+0.147、cFKL(LH)=−0.249；heldout LH 上 FKL 臂两项都更好）。")
    A("")
    A("Δ = KL(base) − KL(arm)，正值 = 更接近教师。total = RKL + FKL。"
      "配对差的 CI 是按轨迹（pool/heldout）或按 row（teacher）"
      "做 cluster bootstrap 的 95% 区间。")
    A("")

    A("## 0. 训练损失尺度（需要与方向效应一起读）")
    A("")
    A("各臂把 RKL/FKL 放在不同象限，而各象限的 base loss 尺度不同"
      "（HL 的 RKL≈2.56 / FKL≈2.10；LH 的 RKL≈2.03 / FKL≈3.36），"
      "所以总 loss 尺度并不相等（大致 benefit > double_fkl > half > reverse）。"
      "下面的配对差是“按该协议实际训练”的净效应，包含这一尺度差。")
    A("")
    A("| arm | step1 loss | 最后一步 loss | 全程平均 loss | RKL/FKL 位置比 |")
    A("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        m = train_metrics.get(arm)
        if m:
            A(f"| {arm} | {m['step1_loss']:.4f} | {m['last_loss']:.4f} "
              f"| {m['mean_loss']:.4f} | {m['fkl_frac']*100:.0f}% FKL |")
        else:
            A(f"| {arm} | — | — | — | — |")
    A("")

    A("## 1. 训练位置上的拟合（pool in-sample，760 点）")
    A("")
    A("| arm | RKL Δ | FKL Δ | total Δ |")
    A("|---|---:|---:|---:|")
    for arm in ARMS:
        A(f"| {arm} | {fmt(get_overall('pool','train760',arm,'rkl','delta'))} "
          f"| {fmt(get_overall('pool','train760',arm,'fkl','delta'))} "
          f"| {fmt(get_overall('pool','train760',arm,'total','delta'))} |")
    A("")
    A("### 按象限（pool in-sample）")
    A("")
    A("| arm | HL RKL Δ | HL FKL Δ | LH RKL Δ | LH FKL Δ |")
    A("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        A(f"| {arm} "
          f"| {fmt(get_overall('pool','train_HL380',arm,'rkl','delta'))} "
          f"| {fmt(get_overall('pool','train_HL380',arm,'fkl','delta'))} "
          f"| {fmt(get_overall('pool','train_LH380',arm,'rkl','delta'))} "
          f"| {fmt(get_overall('pool','train_LH380',arm,'fkl','delta'))} |")
    A("")

    def contrast_table(ds, sub, title):
        A(f"### {title}")
        A("")
        A("| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |")
        A("|---|---|---:|---|---:|---:|")
        for ca, cb in contrasts:
            for metric in METRICS:
                m = get_contrast(ds, sub, f"{ca}-{cb}", metric, "mean_diff")
                lo = get_contrast(ds, sub, f"{ca}-{cb}", metric, "ci_lo")
                hi = get_contrast(ds, sub, f"{ca}-{cb}", metric, "ci_hi")
                fp = get_contrast(ds, sub, f"{ca}-{cb}", metric, "frac_pos")
                cp = get_contrast(ds, sub, f"{ca}-{cb}", metric,
                                  "cluster_frac_pos")
                A(f"| {ca}−{cb} | {metric} | "
                  f"{get_contrast(ds, sub, f'{ca}-{cb}', metric, 'n')} "
                  f"| {fmt(m)} [{fmt(lo)}, {fmt(hi)}] "
                  f"| {fp*100:.1f}% | {cp*100:.1f}% |")
        A("")

    A("## 2. heldout repl64")
    A("")
    contrast_table("heldout", "all", "全部 heldout 位置")
    contrast_table("heldout", "HL", "heldout HL 位置")
    contrast_table("heldout", "LH", "heldout LH 位置")
    A("### heldout 各臂整体")
    A("")
    A("| arm | RKL Δ | FKL Δ | total Δ | total 相对降幅 |")
    A("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        A(f"| {arm} | {fmt(get_overall('heldout','all',arm,'rkl','delta'))} "
          f"| {fmt(get_overall('heldout','all',arm,'fkl','delta'))} "
          f"| {fmt(get_overall('heldout','all',arm,'total','delta'))} "
          f"| {get_overall('heldout','all',arm,'total','delta_rel')*100:+.1f}% |")
    A("")

    A("## 3. teacher 轨迹")
    A("")
    contrast_table("teacher", "all", "全部 teacher 位置")
    contrast_table("teacher", "HL", "teacher HL 位置")
    contrast_table("teacher", "LH", "teacher LH 位置")
    A("### teacher 各臂整体")
    A("")
    A("| arm | RKL Δ | FKL Δ | total Δ | total 相对降幅 |")
    A("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        A(f"| {arm} | {fmt(get_overall('teacher','all',arm,'rkl','delta'))} "
          f"| {fmt(get_overall('teacher','all',arm,'fkl','delta'))} "
          f"| {fmt(get_overall('teacher','all',arm,'total','delta'))} "
          f"| {get_overall('teacher','all',arm,'total','delta_rel')*100:+.1f}% |")
    A("")

    def get_decomp(ds, contrast, sub, field):
        for r in decomp_rows:
            if (r["dataset"] == ds and r["contrast"] == contrast
                    and r["subset"] == sub and r["metric"] == "total"):
                return r[field]
        raise KeyError((ds, contrast, sub))

    A("## 4. 总体差异的象限贡献（total）")
    A("")
    A("每格 = 该象限的逐位置平均差（括号内为对总体平均差的贡献 = 平均差 × 位置占比）。"
      "贡献相加等于总体平均差；这能解释为什么局部排序清楚、总体却接近打平。")
    A("")
    for ds, parts in [
        ("heldout", ["HH", "HL", "LH", "LL"]),
        ("teacher", ["HH", "HL", "LH", "LL"]),
        ("pool", ["train_HL380", "train_LH380", "pool_other"]),
    ]:
        A(f"### {ds}")
        A("")
        A("| contrast | " + " | ".join(parts) + " | 总体 |")
        A("|---|" + "|".join(["---:"] * len(parts)) + "|---:|")
        for ca, cb in [("benefit", "reverse"),
                       ("double_fkl", "benefit"),
                       ("double_fkl", "reverse"),
                       ("lh_rule", "lh_rule_rev"),
                       ("lh_rule", "double_fkl"),
                       ("lh_rule", "reverse")]:
            cells = []
            for p in parts:
                m = get_decomp(ds, f"{ca}-{cb}", p, "mean_diff")
                c = get_decomp(ds, f"{ca}-{cb}", p, "contrib")
                cells.append(f"{fmt(m)} ({fmt(c)})")
            tot = get_decomp(ds, f"{ca}-{cb}", parts[0], "overall_mean_diff")
            A(f"| {ca}−{cb} | " + " | ".join(cells) + f" | {fmt(tot)} |")
        A("")

    A("## 5. 方向净差的保留（混合臂净差 ÷ 单臂净差）")
    A("")
    A("HL 看 FKL 的优势（`reverse−benefit` vs `hl_fkl−hl_rkl`）；"
      "LH 看 FKL 的优势（`benefit−reverse` vs `lh_fkl−lh_rkl`）。"
      "正比值 = 混合臂保留了同向净差；负值 = 方向翻转。"
      "该比值是混合臂之间的净差相对单臂净差缩小了多少，"
      "不能单独区分“本象限换 loss”与“另一象限迁移”的贡献。")
    A("")
    A("| dataset | subset | mixed pair | 单臂净差 | 混合净差 | ratio | 方向翻转 |")
    A("|---|---|---|---:|---:|---:|---|")
    for r in direction_retention_rows:
        A(f"| {r['dataset']} | {r['subset']} | {r['mixed_pair']} "
          f"| {fmt(r['ref_diff'])} | {fmt(r['mixed_diff'])} "
          f"| {r['ratio']:.3f} | {'是' if r['sign_flip'] else '否'} |")
    A("")

    A("## 6. 单臂增益的保留（同象限、同 metric）")
    A("")
    A("每格 = mixed arm 的 Δ ÷ joint4 单 loss 参考臂在同一批/同一象限位置上的 Δ。"
      ">1 表示混合训练比单臂在该 metric 上更强；<1 表示保留比例。")
    A("")
    A("| dataset | subset | mixed arm | metric | ref arm | mixed Δ | ref Δ | ratio |")
    A("|---|---|---|---|---|---:|---:|---:|")
    for r in retention_rows:
        A(f"| {r['dataset']} | {r['subset']} | {r['mixed_arm']} "
          f"| {r['metric']} | {r['ref_arm']} | {r['mixed_delta']:+.4f} "
          f"| {r['ref_delta']:+.4f} | {r['ratio']:.3f} |")
    A("")

    A("## 7. 判读要点")
    A("")
    A("- **benefit − reverse**：两个象限同时交换方向的净差。"
      "local 排序清楚，但总体由 HH/LL 的贡献决定；见第 4 节。")
    A("- **double_fkl − benefit**：只改 HL（RKL→FKL），LH 固定 FKL。"
      "回答“teacher HL 的反号在固定 LH 后是否还成立”。")
    A("- **double_fkl − reverse**：只改 LH（RKL→FKL），HL 固定 FKL。"
      "回答“能否拿回 LH 的局部收益，同时保住 reverse 的 teacher 总体优势”。")
    A("- **lh_rule − lh_rule_rev**：固定 HL=FKL，只改 LH 内部的规则方向；"
      "检验 `p_T(学生 top-1)` 是否能预测 RKL 的跨象限收益。")
    A("- **lh_rule − double_fkl / lh_rule − reverse**：第二轮规则相对两个基线"
      "（teacher LL/HL 损失 vs 学生 heldout 收益）。")
    A("- **benefit − half / half − reverse**：随机各半的插值对照。")
    A("- 方向净差的保留（第 5 节）是混合臂净差相对单臂净差的比例；"
      "它不区分本象限换 loss 与另一象限迁移。")
    A("- heldout / teacher 是独立泛化；pool in-sample 只作拟合检查。"
      "teacher 的幅度通常远小于 student 轨迹。")
    A("- 混合臂只在每个象限训练 380 个点（单臂是 760），"
      "所以与单臂的比较同时包含“位置减半”和“两象限共同更新”两个因素。")
    A("")
    A("产物：`per_arm.csv`、`contrasts.csv`、`retention.csv`、"
      "`quadrant_contrib.csv`、`direction_retention.csv`、`summary.json`。")

    with open(out / "REPORT_zh.md", "w") as f:
        f.write("\n".join(L) + "\n")

    log(f"wrote {out / 'REPORT_zh.md'}")
    log(f"rows: per_arm={len(overall_rows)} contrasts={len(contrast_rows)} "
        f"retention={len(retention_rows)}")


if __name__ == "__main__":
    main()
