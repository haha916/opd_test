#!/usr/bin/env python
"""Summarise the trajectory-refresh branching experiment.

Reads the per-branch ``eval_metrics.jsonl`` + per-position npz files produced by
``train_fixed_pool_branch_rkl.py`` and the free-generation accuracy JSONs from
``score_branch_rollouts.py``.

Outputs:
  * ``analysis.json`` -- curves, endpoint deltas, paired branch contrasts
  * ``REPORT_zh.md``  -- the same in Chinese, with the two reference outcomes

Branch contrasts are paired by *question cluster*: positions are grouped by the
row's ``query``/``cluster`` field and clusters are bootstrapped (percentile CI).

Example:
  python -I scripts/analysis/analyze_branch_refresh.py \
    --work-root work --out-dir results/analysis \
    --set-jsonl train=work/prefixes/train_prefix.jsonl \
    --set-jsonl student=work/prefixes/student_step0100.jsonl \
    --branches A B C
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def _fmt(x):
    return "—" if x is None else f"{x:.3f}"


def cluster_labels(jsonl_path, offsets):
    """Expand per-row query/cluster labels to per-position labels."""
    rows = load_jsonl(jsonl_path)
    n = int(offsets[-1])
    labels = np.empty(n, dtype=object)
    for i, r in enumerate(rows):
        lab = r.get("query", r.get("cluster", i))
        a, b = int(offsets[i]), int(offsets[i + 1])
        labels[a:b] = str(lab)
    if len(rows) != len(offsets) - 1:
        raise ValueError(f"{jsonl_path}: {len(rows)} rows vs "
                         f"{len(offsets) - 1} offsets")
    labels = labels.astype(str)
    return labels


def curve_records(branch_dir):
    path = Path(branch_dir) / "eval_metrics.jsonl"
    if not path.exists():
        return []
    return load_jsonl(path)


def dedup_curve(records, set_name):
    """One point per tokens_seen (mean if duplicated), sorted."""
    by_tok = defaultdict(list)
    for r in records:
        if r.get("set") == set_name:
            by_tok[int(r["tokens_seen"])].append(r)
    out = []
    for tok in sorted(by_tok):
        rs = by_tok[tok]
        out.append({
            "tokens_seen": tok,
            "rkl": float(np.mean([x["rkl"] for x in rs])),
            "fkl": float(np.mean([x["fkl"] for x in rs])),
            "step": int(rs[0]["step"]),
            "npz": rs[-1].get("npz"),
            "n_positions": int(rs[-1]["n_positions"]),
        })
    return out


def load_positions(rec):
    npz = rec.get("npz")
    if not npz or not Path(npz).exists():
        return None
    d = np.load(npz)
    return {
        "rkl": d["rkl"].astype(np.float64),
        "fkl": d["fkl"].astype(np.float64),
        "offsets": d["offsets"],
        "lengths": d["lengths"],
    }


def cluster_bootstrap_diff(rkl_a, rkl_b, labels, n_boot=2000, seed=0):
    """Paired mean difference a-b, resampling clusters with replacement."""
    uniq = np.unique(labels)
    idx_by_cluster = {c: np.where(labels == c)[0] for c in uniq}
    rng = random.Random(seed)
    diffs = []
    n_cl = len(uniq)
    for _ in range(n_boot):
        picks = [uniq[rng.randrange(n_cl)] for _ in range(n_cl)]
        idx = np.concatenate([idx_by_cluster[c] for c in picks])
        diffs.append(float(rkl_a[idx].mean() - rkl_b[idx].mean()))
    diffs = np.asarray(diffs)
    point = float(rkl_a.mean() - rkl_b.mean())
    return {
        "diff": point,
        "ci95": [float(np.percentile(diffs, 2.5)),
                 float(np.percentile(diffs, 97.5))],
        "n_clusters": int(n_cl),
    }


def cluster_bootstrap_mean(values, labels, n_boot=2000, seed=0):
    uniq = np.unique(labels)
    idx_by_cluster = {c: np.where(labels == c)[0] for c in uniq}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picks = [uniq[rng.randrange(len(uniq))] for _ in range(len(uniq))]
        idx = np.concatenate([idx_by_cluster[c] for c in picks])
        means.append(float(values[idx].mean()))
    return {
        "mean": float(values.mean()),
        "ci95": [float(np.percentile(means, 2.5)),
                 float(np.percentile(means, 97.5))],
        "n_clusters": int(len(uniq)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--branches", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--set-jsonl", action="append", default=[],
                    metavar="NAME=PREFIX_JSONL")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    work = Path(args.work_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_paths = {}
    for spec in args.set_jsonl:
        name, path = spec.split("=", 1)
        set_paths[name] = path

    # ---- curves ----------------------------------------------------------
    all_records = {b: curve_records(work / "branches" / b)
                   for b in args.branches}
    set_names = sorted({r["set"] for rs in all_records.values() for r in rs})
    curves = {}
    for b in args.branches:
        curves[b] = {s: dedup_curve(all_records[b], s) for s in set_names}

    final = {}
    for b in args.branches:
        fp = work / "branches" / b / "final.json"
        final[b] = json.loads(fp.read_text()) if fp.exists() else {}

    # The trainer writes the branch objective into each branch's config.json.
    # Older RKL runs have no "loss" field, so default to rkl.
    run_cfg = {}
    cfg_path = work / "branches" / args.branches[0] / "config.json"
    if cfg_path.exists():
        run_cfg = json.loads(cfg_path.read_text())
    train_loss = run_cfg.get("loss", "rkl")
    fkl_weight = float(run_cfg.get("fkl_weight", 1.0))
    if train_loss == "rkl":
        loss_label = "RKL"
    elif train_loss == "fkl":
        loss_label = "FKL"
    elif train_loss == "rkl_fkl":
        loss_label = f"RKL + {fkl_weight:g}×FKL"
    else:
        loss_label = str(train_loss)

    # ---- endpoint per-position arrays -----------------------------------
    labels_by_set = {}
    for s, jsonl in set_paths.items():
        # offsets are identical across branches for the same frozen set
        for b in args.branches:
            cur = curves[b].get(s) or []
            if not cur:
                continue
            pos = load_positions(cur[-1])
            if pos is not None:
                labels_by_set[s] = cluster_labels(jsonl, pos["offsets"])
                break

    endpoint = {}
    for s in set_names:
        endpoint[s] = {}
        for b in args.branches:
            cur = curves[b].get(s) or []
            if not cur:
                continue
            start = cur[0]
            end = cur[-1]
            pos0 = load_positions(start)
            pos1 = load_positions(end)
            rec = {
                "start_tokens": start["tokens_seen"],
                "end_tokens": end["tokens_seen"],
                "start_rkl": start["rkl"],
                "end_rkl": end["rkl"],
                "delta_rkl": end["rkl"] - start["rkl"],
                "start_fkl": start["fkl"],
                "end_fkl": end["fkl"],
                "delta_fkl": end["fkl"] - start["fkl"],
            }
            if pos1 is not None and s in labels_by_set:
                lab = labels_by_set[s]
                rec["end_mean_ci"] = cluster_bootstrap_mean(
                    pos1["rkl"], lab, args.n_boot, args.seed)
                if pos0 is not None:
                    rec["delta_mean_ci"] = cluster_bootstrap_diff(
                        pos1["rkl"], pos0["rkl"], lab, args.n_boot, args.seed)
                rec["positions"] = pos1
                rec["positions_start"] = pos0
                rec["labels"] = lab
            endpoint[s][b] = rec

    # ---- paired branch contrasts at the endpoint -------------------------
    contrasts = {}
    for s in set_names:
        contrasts[s] = {}
        for i, a in enumerate(args.branches):
            for b in args.branches[i + 1:]:
                ra = endpoint[s].get(a)
                rb = endpoint[s].get(b)
                if not ra or not rb or "positions" not in ra or "positions" not in rb:
                    continue
                if len(ra["positions"]["rkl"]) != len(rb["positions"]["rkl"]):
                    continue
                contrasts[s][f"{a}_vs_{b}"] = {
                    "rkl": cluster_bootstrap_diff(
                        ra["positions"]["rkl"], rb["positions"]["rkl"],
                        ra["labels"], args.n_boot, args.seed),
                    "fkl": cluster_bootstrap_diff(
                        ra["positions"]["fkl"], rb["positions"]["fkl"],
                        ra["labels"], args.n_boot, args.seed),
                }

    # ---- accuracy --------------------------------------------------------
    acc_dir = work / "accuracy"
    accuracy = {}
    if acc_dir.exists():
        for p in sorted(acc_dir.glob("*.json")):
            if p.name.startswith("_"):
                continue
            d = json.loads(p.read_text())
            accuracy[p.stem] = {k: d.get(k) for k in
                                ("n_samples", "n_questions", "sample_acc",
                                 "question_acc_mean", "pass_at_k",
                                 "majority_acc", "boxed_rate")}

    analysis = {
        "branches": args.branches,
        "train_loss": train_loss,
        "fkl_weight": fkl_weight,
        "curves": curves,
        "final": final,
        "endpoint": {
            s: {b: {k: v for k, v in rec.items()
                    if k not in ("positions", "positions_start", "labels")}
                for b, rec in per_b.items()}
            for s, per_b in endpoint.items()
        },
        "contrasts": contrasts,
        "accuracy": accuracy,
        "note": ("RKL/FKL use a top-K union estimator with uniform tail floor; "
                 "CI = question-clustered bootstrap."),
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False))

    # ---- markdown --------------------------------------------------------
    lines = []
    lines.append(f"# 轨迹刷新多分支实验：结果摘要（{loss_label} 分支）\n")
    lines.append("A = 继续原冻结 base 轨迹；B = base 在同一批题重采样；"
                 "C = 分支点学生在同一批题重采样。\n")
    if "B2" in args.branches:
        lines.append("B2 = 第二轮独立 base 重采样（pool_base2，不同 seed），"
                     "用于检验 B 抽样波动。\n")
    lines.append("所有分支从同一 checkpoint + optimizer state 出发，"
                 f"训练 loss = {loss_label}，token 归一化与训练 token 预算相同。\n")

    base_branches = [b for b in args.branches if b not in ("A", "C")] or ["B"]
    base_label = "/".join(base_branches)

    order = [s for s in ["train", "student"] if s in set_names]
    order += [s for s in set_names if s not in order]
    for metric in ("rkl", "fkl"):
        mname = metric.upper()
        lines.append(f"\n## 分支终点（{mname}）\n")
        lines.append("| branch | steps | tokens | " +
                     " | ".join(f"{s}-prefix {mname}" for s in order) + " |\n")
        lines.append("|---|---:|---:|" + "---:|" * len(order) + "\n")
        for b in args.branches:
            f = final.get(b, {})
            vals = []
            for s in order:
                ep = endpoint.get(s, {}).get(b)
                vals.append(f"{ep[f'start_{metric}']:.4f} → "
                            f"{ep[f'end_{metric}']:.4f} "
                            f"(Δ {ep[f'delta_{metric}']:+.4f})" if ep else "—")
            lines.append(f"| {b} | {f.get('steps_run', '—')} | "
                         f"{f.get('tokens_seen', '—')} | " +
                         " | ".join(vals) + " |\n")

    for metric in ("rkl", "fkl"):
        mname = metric.upper()
        lines.append(f"\n## 每条前缀集上的 KL 曲线（tokens → mean {mname}）\n")
        for s in set_names:
            lines.append(f"\n### {s}\n")
            for b in args.branches:
                cur = curves[b].get(s) or []
                pts = ", ".join(f"{c['tokens_seen']}:{c[metric]:.4f}"
                                for c in cur)
                lines.append(f"- {b}: {pts}\n")

    lines.append("\n## 终点配对差（question-clustered bootstrap 95% CI）\n")
    lines.append("每行的差值是 row 名里前一个分支减后一个分支。\n")
    for s in set_names:
        lines.append(f"\n### {s}\n")
        if not contrasts.get(s):
            lines.append("（缺少 per-position 数组）\n")
            continue
        lines.append("| contrast | ΔRKL | ΔFKL |\n|---|---:|---:|\n")
        for name, c in contrasts[s].items():
            lines.append(f"| {name} | {c['rkl']['diff']:+.4f} "
                         f"[{c['rkl']['ci95'][0]:+.4f}, "
                         f"{c['rkl']['ci95'][1]:+.4f}] | "
                         f"{c['fkl']['diff']:+.4f} "
                         f"[{c['fkl']['ci95'][0]:+.4f}, "
                         f"{c['fkl']['ci95'][1]:+.4f}] |\n")

    lines.append("\n## 留出题自由生成正确率\n")
    lines.append("| tag | n | sample acc | question acc | pass@k | maj@k |\n")
    lines.append("|---|---:|---:|---:|---:|---:|\n")
    for tag, a in accuracy.items():
        lines.append(f"| {tag} | {a.get('n_samples')} | "
                     f"{_fmt(a.get('sample_acc'))} | "
                     f"{_fmt(a.get('question_acc_mean'))} | "
                     f"{_fmt(a.get('pass_at_k'))} | "
                     f"{_fmt(a.get('majority_acc'))} |\n")

    lines.append("\n## 判读\n")
    lines.append(f"- 本轮分支训练 loss = {loss_label}；下面的“KL”优先看被训练的方向，"
                 "另一个方向作为覆盖/尖锐度的诊断。\n")
    lines.append("- 若 A 的 student-prefix KL 在训练中停滞，而 "
                 f"{base_label}/C 继续下降，"
                 "说明旧轨迹的监督到分支点后不再覆盖学生当前状态。\n")
    lines.append(f"- 若 {base_label} ≈ C 且都优于 A，刷新收益主要来自新的轨迹样本，"
                 "而不是 on-policy 本身；下一步应扩大离线 base 轨迹池。\n")
    lines.append(f"- 若 C 稳定优于 {base_label}，才说明当前学生到了值得重新请教师打分的状态。\n")
    if "B2" in args.branches:
        lines.append("- B2 是新的 base draw：B2−B 反映 B 的抽样波动，"
                     "B2−C 用于判断 on-policy 优势是否稳健。\n")
    if train_loss == "fkl":
        lines.append("- FKL 是 mass-covering：预期 FKL 下降时 RKL 不一定同向；"
                     "若 C 的 FKL 最低但 RKL 上升，说明 on-policy 数据让分布铺得更开。\n")
    elif train_loss == "rkl_fkl":
        lines.append(f"- RKL+FKL 混合（FKL 权重 {fkl_weight:g}）：同时看两个方向，"
                     "避免只看单一 KL 的 mode-seeking 或过平滑。\n")
    if train_loss == "rkl":
        last = "本报告只覆盖一轮 RKL，未混合 FKL。"
    elif train_loss == "fkl":
        last = "本报告只覆盖一轮 FKL，未混合 RKL。"
    elif train_loss == "rkl_fkl":
        last = f"本报告只覆盖一轮 RKL+{fkl_weight:g}×FKL，未扫描其他混合比例。"
    else:
        last = f"本报告只覆盖一轮 {loss_label}。"
    lines.append("- 单首 token 之外的完整轨迹训练成本较高；" + last + "\n")

    (out / "REPORT_zh.md").write_text("".join(lines))
    print(json.dumps({k: v for k, v in analysis.items()
                      if k in ("branches", "final", "accuracy")},
                     indent=2, ensure_ascii=False))
    print(f"saved {out / 'analysis.json'} and {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
