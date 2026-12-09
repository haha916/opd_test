#!/usr/bin/env python
"""Per-problem paired analysis of the 2026-12-03 downstream generation eval.

The aggregate summaries (macro acc@n / pass@n) of the downstream eval hide
where the gains sit.  This script reloads the per-sample records
(``{arm}/{bench}.jsonl``, 8 samples per problem, 30+30+40 problems) and answers
the round-2 questions for the lh_rule / lh_rule_rev pair:

  * per-problem correct counts (c_rule, c_rev) and the three-way split
    only-rule / only-rev / both / neither, per benchmark and macro;
  * conditional means among solved problems (checks the 4.76/8 vs 5.37/8
    decomposition derived from the aggregate table);
  * paired stratified bootstrap (problems resampled within each benchmark, so
    the macro benchmark-equal weighting is preserved) for Delta acc@8,
    Delta pass@8 and the full pass@k curve k=1..8 (unbiased estimator);
  * exact McNemar (binomial, p=0.5) on the pass@8 discordant problems;
  * the same bootstrap for every pair of arms, as context.

Outputs (written to --out-dir)
------------------------------
per_problem_counts.csv   one row per problem: c_<arm> for all arms + category
three_way.csv            three-way split counts/fractions per bench + macro
bootstrap_pair.csv       primary pair: obs delta, 95% CI, bootstrap p
passk_curve.csv          pass@k for both pair arms, delta, CI, p
pair_matrix.csv          every arm pair: Delta acc@8 / Delta pass@8 + CI
REPORT_zh.md             Chinese report

Example
-------
  python -I scripts/analysis/analyze_downstream_per_problem.py \
    --downstream-dir outputs/downstream_eval_20261203 \
    --out-dir outputs/downstream_eval_20261203/per_problem
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO / "outputs/downstream_eval_20261203"
BENCHES = ["aime24", "aime25", "amc23"]
DEFAULT_ARMS = ["base", "reverse", "double_fkl", "lh_rule", "lh_rule_rev"]
DEFAULT_PAIR = ["lh_rule", "lh_rule_rev"]
BOOT_B = 20000
BOOT_SEED = 0
N_SAMPLES = 8
KS = list(range(1, N_SAMPLES + 1))

# pass@k[c][k] = unbiased estimate 1 - C(n-c, k)/C(n, k), n = 8
PK = np.zeros((N_SAMPLES + 1, N_SAMPLES + 1))
for c in range(N_SAMPLES + 1):
    for k in KS:
        fail = comb(N_SAMPLES - c, k) if N_SAMPLES - c >= k else 0
        PK[c, k] = 1.0 - fail / comb(N_SAMPLES, k)


def log(msg):
    print(msg, flush=True)


def load_arm(root: Path, arm: str):
    """Return {bench: {"c": counts, "trunc": truncated counts}} plus raw."""
    out = {}
    for b in BENCHES:
        p = root / arm / f"{b}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        per = {}
        for line in open(p):
            r = json.loads(line)
            per.setdefault(int(r["index"]), []).append(r)
        bad = {i: len(rs) for i, rs in per.items() if len(rs) != N_SAMPLES}
        if bad:
            raise SystemExit(f"{p}: problems with != {N_SAMPLES} samples: {bad}")
        idxs = sorted(per)
        out[b] = {
            "c": np.array([sum(int(r["correct"]) for r in per[i])
                           for i in idxs], dtype=int),
            "trunc": np.array([sum(int(bool(r["truncated"])) for r in per[i])
                               for i in idxs], dtype=int),
        }
    return out


def check_against_summary(root: Path, arm: str, data) -> dict:
    """Rebuild macro acc@8 / pass@8 and compare with all_summary.json."""
    p = root / arm / "all_summary.json"
    if not p.exists():
        return {}
    s = json.load(open(p))
    acc = float(np.mean([data[arm][b]["c"].mean() / N_SAMPLES for b in BENCHES]))
    pas = float(np.mean([(data[arm][b]["c"] > 0).mean() for b in BENCHES]))
    return {
        "arm": arm,
        "rebuilt_macro_acc": acc,
        "summary_macro_acc": s["macro_acc_mean"],
        "acc_match": abs(acc - s["macro_acc_mean"]) < 1e-9,
        "rebuilt_macro_pass8": pas,
        "summary_macro_pass_n": s["macro_pass_n"],
        "pass_match": abs(pas - s["macro_pass_n"]) < 1e-9,
    }


def macro(vals_bench: dict) -> float:
    return float(np.mean([vals_bench[b] for b in BENCHES]))


def arm_metrics(data, arm) -> dict:
    """Per-bench and macro acc@8 / pass@k values for one arm."""
    per_bench_acc, per_bench_pass = {}, {}
    pk_bench = {k: {} for k in KS}
    for b in BENCHES:
        c = data[arm][b]["c"]
        per_bench_acc[b] = c.mean() / N_SAMPLES
        per_bench_pass[b] = (c > 0).astype(float)
        for k in KS:
            pk_bench[k][b] = PK[c, k]
    out = {
        "acc_bench": per_bench_acc,
        "pass8_bench": per_bench_pass,
        "acc": macro(per_bench_acc),
        "pass8": macro({b: v.mean() for b, v in per_bench_pass.items()}),
    }
    for k in KS:
        out[f"pass{k}"] = macro({b: v.mean() for b, v in pk_bench[k].items()})
    return out


def paired_bootstrap(data, arm_a, arm_b, B=BOOT_B, seed=BOOT_SEED):
    """Stratified paired bootstrap (problems within each benchmark).

    Delta = arm_a - arm_b, weighted as the summary does (benchmarks equal,
    problems equal within a benchmark).
    """
    rng = np.random.default_rng(seed)
    idx = {b: np.arange(len(data[arm_a][b]["c"])) for b in BENCHES}
    n_b = {b: len(v) for b, v in idx.items()}

    def stat(sample_idx):
        accs, pass8s = [], []
        pk = {k: [] for k in KS}
        for b in BENCHES:
            i = sample_idx[b]
            ca, cb = data[arm_a][b]["c"][i], data[arm_b][b]["c"][i]
            accs.append((ca.mean() - cb.mean()) / N_SAMPLES)
            pass8s.append((ca > 0).mean() - (cb > 0).mean())
            for k in KS:
                pk[k].append((PK[ca, k] - PK[cb, k]).mean())
        return (float(np.mean(accs)), float(np.mean(pass8s)),
                {k: float(np.mean(pk[k])) for k in KS})

    obs_acc, obs_pass8, obs_pk = stat(idx)
    reps_acc, reps_pass8 = np.empty(B), np.empty(B)
    reps_pk = {k: np.empty(B) for k in KS}
    for t in range(B):
        si = {b: rng.integers(0, n_b[b], n_b[b]) for b in BENCHES}
        a, p8, pkk = stat(si)
        reps_acc[t], reps_pass8[t] = a, p8
        for k in KS:
            reps_pk[k][t] = pkk[k]

    def ci(reps):
        return [float(np.quantile(reps, 0.025)),
                float(np.quantile(reps, 0.975))]

    def pval(reps):
        """Two-sided bootstrap p: 2 x minority tail mass on the wrong side
        of 0 (H0: delta = 0).  Equivalent to reading whether the percentile
        CI excludes 0."""
        lo = (np.sum(reps <= 0) + 1) / (B + 1)
        hi = (np.sum(reps > 0) + 1) / (B + 1)
        return float(min(1.0, 2.0 * min(lo, hi)))

    res = {
        "acc": {"obs": obs_acc, "ci": ci(reps_acc), "p": pval(reps_acc)},
        "pass8": {"obs": obs_pass8, "ci": ci(reps_pass8), "p": pval(reps_pass8)},
    }
    for k in KS:
        res[f"pass{k}"] = {"obs": obs_pk[k], "ci": ci(reps_pk[k]),
                           "p": pval(reps_pk[k])}
    return res


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test under p=0.5 (small=p method)."""
    pmfs = [comb(n, x) / 2 ** n for x in range(n + 1)]
    obs = pmfs[k]
    p = sum(pf for pf in pmfs if pf <= obs + 1e-15)
    return min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--downstream-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--pair", nargs=2, default=DEFAULT_PAIR,
                    help="arm_a arm_b; deltas reported as a - b")
    ap.add_argument("--boot", type=int, default=BOOT_B)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    root, out_dir = Path(args.downstream_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_a, arm_b = args.pair
    for a in args.pair:
        if a not in args.arms:
            raise SystemExit(f"pair arm {a} not in --arms")

    log(f"loading {len(args.arms)} arms x {len(BENCHES)} benches from {root}")
    data = {arm: load_arm(root, arm) for arm in args.arms}

    # problem alignment across arms
    for arm in args.arms:
        for b in BENCHES:
            if len(data[arm][b]["c"]) != len(data[arm_a][b]["c"]):
                raise SystemExit(f"{arm}/{b}: problem count mismatch")

    checks = [check_against_summary(root, arm, data) for arm in args.arms]
    for c in checks:
        log(f"  {c['arm']}: acc rebuilt={c['rebuilt_macro_acc']:.6f} "
            f"summary={c['summary_macro_acc']:.6f} match={c['acc_match']}; "
            f"pass8 rebuilt={c['rebuilt_macro_pass8']:.6f} "
            f"summary={c['summary_macro_pass_n']:.6f} match={c['pass_match']}")

    # ---------------- per-problem table -------------------------------------
    with open(out_dir / "per_problem_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bench", "index"]
                   + [f"c_{arm}" for arm in args.arms]
                   + [f"trunc_{arm}" for arm in args.arms]
                   + ["category"])
        for b in BENCHES:
            for i in range(len(data[arm_a][b]["c"])):
                ca = int(data[arm_a][b]["c"][i])
                cb = int(data[arm_b][b]["c"][i])
                if ca > 0 and cb > 0:
                    cat = "both"
                elif ca > 0:
                    cat = "only_a"
                elif cb > 0:
                    cat = "only_b"
                else:
                    cat = "neither"
                w.writerow([b, i]
                           + [int(data[arm][b]["c"][i]) for arm in args.arms]
                           + [int(data[arm][b]["trunc"][i]) for arm in args.arms]
                           + [cat])

    # ---------------- three-way split ---------------------------------------
    cats = ["both", "only_a", "only_b", "neither"]
    cat_names = {"both": "both_solved", "only_a": f"only_{arm_a}",
                 "only_b": f"only_{arm_b}", "neither": "neither"}
    three_rows = []
    for b in BENCHES:
        ca = data[arm_a][b]["c"]
        cb = data[arm_b][b]["c"]
        n = len(ca)
        for cat in cats:
            m = {"both": (ca > 0) & (cb > 0), "only_a": (ca > 0) & (cb == 0),
                 "only_b": (ca == 0) & (cb > 0), "neither": (ca == 0) & (cb == 0)}[cat]
            sel_a, sel_b = ca[m], cb[m]
            row = {
                "bench": b, "category": cat_names[cat], "n_problems": int(m.sum()),
                "frac": float(m.mean()) if n else 0.0,
                "mean_c_a": float(sel_a.mean()) / N_SAMPLES if m.sum() else None,
                "mean_c_b": float(sel_b.mean()) / N_SAMPLES if m.sum() else None,
                "trunc_rate_a": (float(data[arm_a][b]["trunc"][m].mean()) / N_SAMPLES
                                 if m.sum() and N_SAMPLES else None),
                "trunc_rate_b": (float(data[arm_b][b]["trunc"][m].mean()) / N_SAMPLES
                                 if m.sum() else None),
            }
            three_rows.append(row)
    # macro fractions
    for cat in cats:
        fr = [r["frac"] for r in three_rows if r["category"] == cat_names[cat]]
        three_rows.append({"bench": "macro", "category": cat_names[cat],
                           "n_problems": None,
                           "frac": float(np.mean(fr)),
                           "mean_c_a": None, "mean_c_b": None,
                           "trunc_rate_a": None, "trunc_rate_b": None})

    # ---------------- conditional means -------------------------------------
    cond = {}
    for b in BENCHES:
        ca = data[arm_a][b]["c"]
        cb = data[arm_b][b]["c"]
        cond[b] = {
            "n_a_solved": int((ca > 0).sum()), "n_b_solved": int((cb > 0).sum()),
            "mean_c_a_given_a_solved": float(ca[ca > 0].mean()) / N_SAMPLES if (ca > 0).any() else None,
            "mean_c_b_given_b_solved": float(cb[cb > 0].mean()) / N_SAMPLES if (cb > 0).any() else None,
            "n_union_solved": int(((ca > 0) | (cb > 0)).sum()),
            "mean_c_a_given_union": float(ca[(ca > 0) | (cb > 0)].mean()) / N_SAMPLES if ((ca > 0) | (cb > 0)).any() else None,
            "mean_c_b_given_union": float(cb[(ca > 0) | (cb > 0)].mean()) / N_SAMPLES if ((ca > 0) | (cb > 0)).any() else None,
        }
    cond_macro = {
        k: (float(np.mean([cond[b][k] for b in BENCHES]))
            if all(cond[b][k] is not None for b in BENCHES) else None)
        for k in next(iter(cond.values()))
    }

    # ---------------- primary pair bootstrap --------------------------------
    log(f"bootstrap pair {arm_a} - {arm_b} (B={args.boot}, seed={args.seed})")
    pair_boot = paired_bootstrap(data, arm_a, arm_b, args.boot, args.seed)

    # McNemar exact test on pass@8
    n01 = n10 = 0  # a solved/b not ; a not/b solved
    for b in BENCHES:
        ca, cb = data[arm_a][b]["c"], data[arm_b][b]["c"]
        n01 += int(((ca > 0) & (cb == 0)).sum())
        n10 += int(((ca == 0) & (cb > 0)).sum())
    mcnemar_p = binom_two_sided(min(n01, n10), n01 + n10) if n01 + n10 else 1.0

    with open(out_dir / "bootstrap_pair.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "obs_delta", "ci_lo", "ci_hi", "boot_p"])
        for metric in ["acc", "pass8"] + [f"pass{k}" for k in KS]:
            r = pair_boot[metric]
            w.writerow([metric, f"{r['obs']:.6f}",
                        f"{r['ci'][0]:.6f}", f"{r['ci'][1]:.6f}",
                        f"{r['p']:.5f}"])

    with open(out_dir / "three_way.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(three_rows[0].keys()))
        w.writeheader()
        for r in three_rows:
            w.writerow({k: ("" if v is None else
                            (f"{v:.6f}" if isinstance(v, float) else v))
                        for k, v in r.items()})

    # ---------------- pass@k curve ------------------------------------------
    met_a, met_b = arm_metrics(data, arm_a), arm_metrics(data, arm_b)
    with open(out_dir / "passk_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", f"passk_{arm_a}", f"passk_{arm_b}", "delta",
                    "ci_lo", "ci_hi", "boot_p"])
        for k in KS:
            r = pair_boot[f"pass{k}"]
            w.writerow([k, f"{met_a[f'pass{k}']:.6f}",
                        f"{met_b[f'pass{k}']:.6f}", f"{r['obs']:.6f}",
                        f"{r['ci'][0]:.6f}", f"{r['ci'][1]:.6f}",
                        f"{r['p']:.5f}"])

    # ---------------- all-pairs matrix --------------------------------------
    pairs = list(combinations(args.arms, 2))
    log(f"bootstrap {len(pairs)} arm pairs")
    matrix_rows = []
    for a, b in pairs:
        r = paired_bootstrap(data, a, b, args.boot, args.seed)
        for metric in ("acc", "pass8"):
            rr = r[metric]
            matrix_rows.append({
                "arm_a": a, "arm_b": b, "metric": metric,
                "obs_delta": rr["obs"],
                "ci_lo": rr["ci"][0], "ci_hi": rr["ci"][1], "boot_p": rr["p"],
            })
    with open(out_dir / "pair_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        w.writeheader()
        for r in matrix_rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    # ---------------- summary json + report ---------------------------------
    def met_json(m):
        out = {}
        for k, v in m.items():
            if isinstance(v, dict):
                out[k] = {b: float(np.mean(x)) for b, x in v.items()}
            elif isinstance(v, (np.floating, float, int)):
                out[k] = float(v)
            else:
                out[k] = v
        return out

    summary = {
        "pair": [arm_a, arm_b],
        "arms": args.arms,
        "benches": BENCHES,
        "n_problems": {b: int(len(data[arm_a][b]["c"])) for b in BENCHES},
        "n_samples": N_SAMPLES,
        "summary_checks": checks,
        "cond_means": {"per_bench": cond, "macro": cond_macro},
        "mcnemar_pass8": {"n_only_a": n01, "n_only_b": n10, "p": mcnemar_p},
        "pair_boot": {k: {"obs": v["obs"], "ci": v["ci"], "p": v["p"]}
                      for k, v in pair_boot.items()},
        "arm_metrics": {arm_a: met_json(met_a), arm_b: met_json(met_b)},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    write_report(out_dir, summary, three_rows, cat_names, arm_a, arm_b,
                 args, matrix_rows, met_a, met_b)
    log(f"done -> {out_dir}/REPORT_zh.md")


def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def write_report(out_dir, summary, three_rows, cat_names, arm_a, arm_b,
                 args, matrix_rows, met_a, met_b):
    pb = summary["pair_boot"]
    cm = summary["cond_means"]["macro"]
    n01 = summary["mcnemar_pass8"]["n_only_a"]
    n10 = summary["mcnemar_pass8"]["n_only_b"]
    mp = summary["mcnemar_pass8"]["p"]

    L = []
    L.append(f"# 下游逐题配对分析（{arm_a} vs {arm_b}，2026-12-03 评测）")
    L.append("")
    L.append("## 数据与验证")
    L.append("")
    L.append(f"- 臂：{', '.join(summary['arms'])}；基准：{', '.join(summary['benches'])}"
             f"；题数 {summary['n_problems']}，每题 n={summary['n_samples']} 采样"
             f"（T=1.0，top_p=1.0，max 12288）。")
    ok = all(c["acc_match"] and c["pass_match"] for c in summary["summary_checks"])
    L.append(f"- 由逐题计数重建 macro acc@8 / pass@8，与 `all_summary.json` 全部一致：{ok}。")
    L.append("- bootstrap：题目在基准内分层重采样（B="
             f"{args.boot}，seed={args.seed}），保持汇总表的宏平均权重"
             "（基准等权、题内等权）。p 值为双侧 bootstrap 符号检验"
             "（重采样分布过 0 比例 ×2），与百分位 CI 是否含 0 一致；"
             "区间是题目重采样，不含训练种子方差。")
    L.append("")
    L.append("## 三分类：收益落在哪些题上")
    L.append("")
    L.append("| 类别 | macro 题数占比 | 含义 |")
    L.append("|---|---:|---|")
    desc = {"both_solved": "两臂都至少对一次", f"only_{arm_a}": f"仅 {arm_a} 至少对一次",
            f"only_{arm_b}": f"仅 {arm_b} 至少对一次", "neither": "两臂都没有对过"}
    for cat in cats_order(cat_names):
        row = next(r for r in three_rows
                   if r["bench"] == "macro" and r["category"] == cat)
        L.append(f"| {cat} | {row['frac']:.3f} | {desc[cat]} |")
    L.append("")
    L.append(f"pass@8 不一致题（McNemar）：{arm_a} 独解 {n01}，{arm_b} 独解 {n10}，"
             f"精确二项检验 p={mp:.3f}。")
    L.append("")
    L.append("## 解出题内的稳定度（验证汇总表反推的条件均值）")
    L.append("")
    L.append("| 口径 | " + arm_a + " | " + arm_b + " |")
    L.append("|---|---:|---:|")
    L.append(f"| 各自解出题内平均正确率 | {fmt(cm['mean_c_a_given_a_solved'])} "
             f"| {fmt(cm['mean_c_b_given_b_solved'])} |")
    L.append(f"| 并集内平均正确率 | {fmt(cm['mean_c_a_given_union'])} "
             f"| {fmt(cm['mean_c_b_given_union'])} |")
    L.append("")
    L.append("解出题数（macro）："
             f"{arm_a} {cm['n_a_solved']:.2f}，{arm_b} {cm['n_b_solved']:.2f}，"
             f"并集 {cm['n_union_solved']:.2f}。")
    a8 = cm["mean_c_a_given_a_solved"] * 8 if cm["mean_c_a_given_a_solved"] else None
    b8 = cm["mean_c_b_given_b_solved"] * 8 if cm["mean_c_b_given_b_solved"] else None
    L.append("")
    L.append(f"注：从汇总表反推的条件均值（macro acc/pass 比 ×8）是"
             f" {arm_a} ≈4.76/8、{arm_b} ≈5.37/8；逐题精确值（上表宏平均口径）"
             f"为 {fmt(a8, 2)}/8 与 {fmt(b8, 2)}/8。方向一致"
             "（rev 在已解题内更稳），反推值因基准加权方式略有偏差。")
    L.append("")
    L.append("## 配对 bootstrap：Δacc 与 pass@k 曲线")
    L.append("")
    L.append(f"Δacc@8 = {pb['acc']['obs']:+.4f}"
             f"（95% CI [{pb['acc']['ci'][0]:+.4f}, {pb['acc']['ci'][1]:+.4f}]，"
             f"p={pb['acc']['p']:.3f}）；"
             f"Δpass@8 = {pb['pass8']['obs']:+.4f}"
             f"（CI [{pb['pass8']['ci'][0]:+.4f}, {pb['pass8']['ci'][1]:+.4f}]，"
             f"p={pb['pass8']['p']:.3f}）。")
    L.append("")
    L.append("| k | " + f"pass@k {arm_a}" + " | " + f"pass@k {arm_b}"
             + " | Δ | 95% CI | p |")
    L.append("|---:|---:|---:|---:|---|---:|")
    for k in KS:
        r = pb[f"pass{k}"]
        L.append(f"| {k} | {met_a[f'pass{k}']:.4f} | {met_b[f'pass{k}']:.4f} "
                 f"| {r['obs']:+.4f} | [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] "
                 f"| {r['p']:.3f} |")
    s1 = np.sign(pb["pass1"]["obs"])
    sign_flip = next((k for k in KS[1:]
                      if s1 != 0 and np.sign(pb[f"pass{k}"]["obs"]) != s1), None)
    L.append("")
    if sign_flip:
        L.append(f"Δpass@k 相对 k=1 的符号在 k={sign_flip} 首次翻转（k=1 即 "
                 "acc@8）；即采样预算 ≥" + str(sign_flip) + " 次时排序反转，"
                 "两个汇总指标的差异来自覆盖 vs 稳定度。")
    else:
        L.append("Δpass@k 在 k=1..8 全程不变号。")
    L.append("")
    L.append("## 全臂两两对照（背景）")
    L.append("")
    L.append("| arm_a | arm_b | metric | Δ | 95% CI | p |")
    L.append("|---|---|---|---:|---|---:|")
    for r in matrix_rows:
        L.append(f"| {r['arm_a']} | {r['arm_b']} | {r['metric']} "
                 f"| {r['obs_delta']:+.4f} | [{r['ci_lo']:+.4f}, "
                 f"{r['ci_hi']:+.4f}] | {r['boot_p']:.3f} |")
    L.append("")
    L.append("## 判读（对应计划第 3 步）")
    L.append("")
    sig_acc = pb["acc"]["p"] < 0.05
    sig_pass = pb["pass8"]["p"] < 0.05
    if not sig_acc and not sig_pass:
        L.append("- 两个汇总指标的配对差都不显著：现有 100 题 × 8 采样不足以把"
                 " rule/rev 之差从题目抽样噪声里分出来。与 KL 局部差"
                 "（LH 局部显著、跨象限打平）合在一起，支持把它们当作同一"
                 "量级的两个变体，而不是方向性结论。")
    else:
        L.append(f"- 显著项：{'Δacc' if sig_acc else ''}"
                 f"{'Δpass@8' if sig_pass else ''}；解释按三分类表落到具体题上。")
    L.append("- 逐题计数已存 `per_problem_counts.csv`；后续若加新题或新采样，"
             "直接在同一文件上重跑本脚本即可得到配对区间。")
    L.append("")
    (out_dir / "REPORT_zh.md").write_text("\n".join(L) + "\n")


def cats_order(cat_names):
    return [cat_names[c] for c in ["both", "only_a", "only_b", "neither"]]


if __name__ == "__main__":
    main()
