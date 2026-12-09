#!/usr/bin/env python
"""Per-token RKL-vs-FKL conflict analysis over probe_logit_conflict.py outputs.

Reads each spec dir under outputs/logit_conflict_full_20261205/:
  positions.csv  (per-position: masses, force_top, c_baseline, cos_fn)
  per_token.csv  (per conflicted token: pS,pT,gzR,gzF,minforce)
Regions are deduped to the largest-coverage spec (p2_*_all > p0_lh > p1_*)
so overlapping samples are not double counted.

Per token row computes:
  lr        = log(pS/pT)
  relforce  = minforce / force_top            ("bet size" of the flip)
  fratio    = |gzR| / |gzF|                   (>1 RKL pushes harder)
  flipband  = (lr + 1 < c)                    (12-05 flip condition)

Outputs (under --out-dir, default <root>/per_token_analysis):
  stratum_category.csv     conflict-pS/weighted mass share by token category
  token_profile_by_stratum.csv  top tokens per stratum (by pS and by weighted)
  flip_band.csv            flip-band membership, lr/c, force asymmetry
  severity_consistency.csv mass vs force-weighted mass agreement + quadrants
  token_overlap.csv        Jaccard of top-50 token sets across strata
  top_examples.csv         deepest flips by pS*relforce
  REPORT_zh.md             Chinese summary (only with --write-report)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["english", "punct", "digit", "latex/symbol", "chinese", "whitespace",
        "other"]


def _bytes_to_unicode():
    """GPT-2 byte<->unicode table (Qwen byte-level BPE uses the same)."""
    bs = list(range(ord("!"), ord("~") + 1)) + \
        list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def piece_to_text(piece: str) -> str:
    """Undo BPE byte-mangling: 'æ¯ıä¸ª' -> '每个'; 'Ġ$' -> ' $'."""
    raw = bytes(_U2B[ch] for ch in piece if ch in _U2B)
    return raw.decode("utf-8", errors="replace")


def classify(s: str) -> str:
    """Classify an ALREADY-decoded piece (tokstr)."""
    if s.strip() == "":
        return "whitespace"
    if any("\u4e00" <= ch <= "\u9fff" for ch in s):
        return "chinese"
    core = s.strip()
    if core and all(ch.isdigit() for ch in core):
        return "digit"
    if any(ch.isalpha() and ord(ch) < 128 for ch in core):
        return "english"
    if any(ch in "\\{}[]()^_=+-*/<>|*$" for ch in core):
        return "latex/symbol"
    return "punct"


def load_region(root: Path, region: str):
    """Pick the largest-coverage spec dir for a region; return merged frames."""
    prefs = {"HH": ["p2_hh_all", "p1_hh"], "LL": ["p2_ll_all", "p1_ll"],
             "LH": ["p0_lh"], "HL": ["p2_hl"]}
    for spec in prefs[region]:
        d = root / spec
        if (d / "positions.csv").exists():
            pos = pd.read_csv(d / "positions.csv")
            tok = pd.read_csv(d / "per_token.csv")
            for df in (pos, tok):
                df["region"] = region
            return spec, pos, tok
    return None, None, None


SPECS_PRIORITY = ["p2_hh_all", "p2_ll_all", "p0_lh", "p2_hl",
                  "p1_hh", "p1_ll"]


def load_all(root: Path):
    """Merge all spec dirs, deduping positions by (traj,pos) with the
    largest-coverage spec winning (SPECS_PRIORITY order)."""
    pos_frames, tok_frames, src = [], [], {}
    for rank, spec in enumerate(SPECS_PRIORITY):
        d = root / spec
        if not (d / "positions.csv").exists():
            continue
        pos = pd.read_csv(d / "positions.csv")
        tok = pd.read_csv(d / "per_token.csv")
        pos["spec"] = tok["spec"] = spec
        pos["rank"] = tok["rank"] = rank
        pos_frames.append(pos)
        tok_frames.append(tok)
        src[spec] = len(pos)
    if not pos_frames:
        return None, None, {}
    pos = pd.concat(pos_frames, ignore_index=True)
    tok = pd.concat(tok_frames, ignore_index=True)
    pos = pos.sort_values("rank") \
        .drop_duplicates(["traj", "pos"], keep="first")
    tok = tok.merge(pos[["traj", "pos", "spec"]], on=["traj", "pos",
                                                      "spec"], how="inner")
    return pos, tok, src


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",
                    default="outputs/logit_conflict_full_20261205")
    ap.add_argument("--out-dir", default=None,
                    help="default <root>/per_token_analysis")
    ap.add_argument("--top-tokens", type=int, default=50)
    ap.add_argument("--write-report", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out_dir or root / "per_token_analysis")
    out.mkdir(parents=True, exist_ok=True)

    pos, tok, src = load_all(root)
    if pos is None:
        raise SystemExit(f"no spec dirs with positions.csv under {root}")
    for spec, n in src.items():
        print(f"spec {spec}: {n} positions")
    print(f"after dedupe: positions={len(pos)} "
          f"conflict-token-rows={len(tok)}")

    # ---- join position-level fields onto token rows -------------------
    key = ["traj", "pos", "region"]
    pos_key = pos[key + ["top1match", "trained", "force_top", "c_baseline",
                         "conflict_mass_ps", "conflict_mass_w",
                         "rkl", "fkl"]].copy()
    tok = tok.merge(pos_key, on=key, how="left", suffixes=("", "_p"))
    import ast
    tok["tokstr"] = tok["piece"].map(
        lambda s: piece_to_text(ast.literal_eval(s)))
    tok["cat"] = tok["tokstr"].map(classify)
    tok["lr"] = np.log(np.clip(tok["pS"], 1e-30, None)) - \
        np.log(np.clip(tok["pT"], 1e-30, None))
    tok["relforce"] = tok["minforce"] / tok["force_top"].clip(lower=1e-30)
    tok["fratio"] = tok["gzR"].abs() / tok["gzF"].abs().clip(lower=1e-30)
    tok["flipband"] = tok["lr"] + 1.0 < tok["c_baseline"]
    tok["weighted"] = tok["pS"] * tok["relforce"]
    tok["stratum"] = (tok["region"] + "|match=" +
                      tok["top1match"].astype(int).astype(str) + "|" +
                      np.where(tok["trained"].astype(bool), "trained",
                               "other"))

    # ---- A. stratum x category ---------------------------------------
    rows = []
    for st, g in tok.groupby("stratum"):
        tot_ps, tot_w = g["pS"].sum(), g["weighted"].sum()
        r = {"stratum": st, "n_rows": len(g),
             "n_positions": int(len(g[["traj", "pos"]].drop_duplicates())),
             "total_pS": tot_ps, "total_weighted": tot_w}
        for c in CATS:
            gc_ = g[g["cat"] == c]
            r[f"ps_{c}"] = float(gc_["pS"].sum())
            r[f"ps_share_{c}"] = float(gc_["pS"].sum() / tot_ps) \
                if tot_ps > 0 else float("nan")
            r[f"w_share_{c}"] = float(gc_["weighted"].sum() / tot_w) \
                if tot_w > 0 else float("nan")
        rows.append(r)
    cat_df = pd.DataFrame(rows)
    cat_df.to_csv(out / "stratum_category.csv", index=False)

    # ---- B. token profile per stratum ---------------------------------
    prof_rows = []
    for st, g in tok.groupby("stratum"):
        agg = g.groupby(["token_id", "tokstr", "cat"]).agg(
            n_positions=("pos", "count"), total_pS=("pS", "sum"),
            total_pT=("pT", "sum"), total_weighted=("weighted", "sum"),
            mean_lr=("lr", "mean"), mean_relforce=("relforce", "mean"),
            mean_fratio=("fratio", "mean")).reset_index()
        agg["stratum"] = st
        top_ps = agg.sort_values("total_pS", ascending=False) \
            .head(args.top_tokens)
        top_w = agg.sort_values("total_weighted", ascending=False) \
            .head(args.top_tokens)
        top_ps["rank_by"], top_w["rank_by"] = "pS", "weighted"
        prof_rows += [top_ps, top_w]
    prof = pd.concat(prof_rows, ignore_index=True) if prof_rows else \
        pd.DataFrame()
    prof.to_csv(out / "token_profile_by_stratum.csv", index=False)

    # ---- C. flip band + force asymmetry -------------------------------
    fb_rows = []
    for st, g in tok.groupby("stratum"):
        fb_rows.append({
            "stratum": st, "n_rows": len(g),
            "share_flipband": float(g["flipband"].mean()),
            "median_lr": float(g["lr"].median()),
            "median_c": float(g["c_baseline"].median()),
            "share_pS_gt_pT": float((g["pS"] > g["pT"]).mean()),
            "median_pS": float(g["pS"].median()),
            "median_relforce": float(g["relforce"].median()),
            "share_fratio_gt2": float((g["fratio"] > 2).mean()),
            "share_fratio_lt_half": float((g["fratio"] < 0.5).mean()),
            "median_fratio": float(g["fratio"].median()),
        })
    fb = pd.DataFrame(fb_rows)
    fb.to_csv(out / "flip_band.csv", index=False)

    # ---- D. severity consistency (position level) ---------------------
    sev_rows = []
    for st, g in pos.groupby(pos["region"] + "|match=" +
                             pos["top1match"].astype(int).astype(str) +
                             "|" + np.where(pos["trained"].astype(bool),
                                            "trained", "other")):
        m, w = g["conflict_mass_ps"], g["conflict_mass_w"]
        q_big_small = int(((m > 0.1) & (w < 0.02)).sum())   # 大赌注小力
        q_small_big = int(((m < 0.1) & (w > 0.02)).sum())   # 小赌注大力
        sev_rows.append({
            "stratum": st, "n": len(g),
            "spearman_mass_w": spearman(m, w),
            "spearman_mass_t01_w": spearman(g["conflict_mass_t01"], w),
            "q_bigbet_smallforce": q_big_small,
            "q_smallbet_bigforce": q_small_big,
            "pct_bigbet_smallforce": 100 * q_big_small / len(g),
            "pct_smallbet_bigforce": 100 * q_small_big / len(g),
            "median_mass": float(m.median()),
            "median_mass_w": float(w.median()),
        })
    sev = pd.DataFrame(sev_rows)
    sev.to_csv(out / "severity_consistency.csv", index=False)

    # ---- E. cross-stratum token overlap -------------------------------
    sets = {}
    for st, g in tok.groupby("stratum"):
        agg = g.groupby("token_id")["weighted"].sum()
        sets[st] = set(agg.sort_values(ascending=False)
                       .head(args.top_tokens).index)
    keys = sorted(sets)
    ov_rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            inter = len(sets[a] & sets[b])
            uni = len(sets[a] | sets[b])
            ov_rows.append({"stratum_a": a, "stratum_b": b,
                            "jaccard": inter / uni if uni else float("nan"),
                            "inter": inter, "union": uni})
    ov = pd.DataFrame(ov_rows).sort_values("jaccard", ascending=False)
    ov.to_csv(out / "token_overlap.csv", index=False)

    # ---- F. deepest examples ------------------------------------------
    ex = tok.sort_values("weighted", ascending=False).head(30)
    ex_out = ex[["stratum", "traj", "pos", "token_id", "tokstr", "cat",
                 "pS", "pT", "lr", "gzR", "gzF", "minforce", "relforce",
                 "fratio", "weighted", "flipband"]]
    ex_out.to_csv(out / "top_examples.csv", index=False)

    (out / "summary.json").write_text(json.dumps(
        {"regions_src": src, "n_positions": int(len(pos)),
         "n_token_rows": int(len(tok))}, indent=2))
    print(f"wrote {out}")

    if args.write_report:
        write_report(out, pos, tok, cat_df, fb, sev, ov, ex_out, src)


def write_report(out, pos, tok, cat_df, fb, sev, ov, ex, src):
    L = ["# 逐 token RKL/FKL 冲突分析（全量重跑版）", "",
         f"数据：`outputs/logit_conflict_full_20261205/` 各 spec 的 "
         f"per_token.csv（区域来源 {json.dumps(src)}），"
         f"共 {len(pos)} 位置、{len(tok)} 行冲突 token。", ""]

    L.append("## 1. 冲突 token 的类别构成（文风 vs 内容）")
    L.append("")
    L.append("| stratum | n_rows | " +
             " | ".join(f"{c}" for c in CATS) + " |")
    L.append("|---|---|" + "---|" * len(CATS))
    for _, r in cat_df.iterrows():
        cells = [f"{r['ps_share_' + c]:.1%}" if not np.isnan(
            r.get("ps_share_" + c, float("nan"))) else "–" for c in CATS]
        L.append(f"| {r['stratum']} | {int(r['n_rows'])} | " +
                 " | ".join(cells) + " |")
    L.append("")
    L.append("（单元格 = 该类别冲突 token 的 pS 质量占比）")
    L.append("")

    L.append("## 2. 反号带条件与力不对称（逐 token）")
    L.append("")
    L.append("| stratum | 反号带占比(lr+1<c) | median lr | median c | "
             "pS>pT 占比 | median \\|gzR\\|/\\|gzF\\| | RKL 主导(>2x) | "
             "FKL 主导(<0.5x) | median relforce |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in fb.iterrows():
        L.append(f"| {r['stratum']} | {r['share_flipband']:.1%} | "
                 f"{r['median_lr']:+.2f} | {r['median_c']:.3f} | "
                 f"{r['share_pS_gt_pT']:.1%} | {r['median_fratio']:.2f} | "
                 f"{r['share_fratio_gt2']:.1%} | "
                 f"{r['share_fratio_lt_half']:.1%} | "
                 f"{r['median_relforce']:.3f} |")
    L.append("")

    L.append("## 3. mass 排序 vs 按力加权排序的一致性")
    L.append("")
    L.append("| stratum | n | Spearman(mass, mass_w) | 大赌注小力% | "
             "小赌注大力% |")
    L.append("|---|---|---|---|---|")
    for _, r in sev.iterrows():
        L.append(f"| {r['stratum']} | {int(r['n'])} | "
                 f"{r['spearman_mass_w']:.3f} | "
                 f"{r['pct_bigbet_smallforce']:.1f}% | "
                 f"{r['pct_smallbet_bigforce']:.1f}% |")
    L.append("")
    L.append("（大赌注小力 = mass_ps>0.1 且 mass_w<0.02；小赌注大力反之）")
    L.append("")

    L.append("## 4. 跨 stratum 冲突 token 集重叠（top-50 Jaccard）")
    L.append("")
    for _, r in ov.head(10).iterrows():
        L.append(f"- {r['stratum_a']} × {r['stratum_b']}: "
                 f"Jaccard={r['jaccard']:.2f} ({int(r['inter'])}/"
                 f"{int(r['union'])})")
    L.append("")

    L.append("## 5. 最深冲突 token 示例（top 20 by pS·relforce）")
    L.append("")
    L.append("| stratum | token | cat | pS | pT | lr | relforce | "
             "\\|gzR\\|/\\|gzF\\| |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in ex.head(20).iterrows():
        t = str(r["tokstr"]).replace("|", "\\|").replace("\n", "\\n")
        L.append(f"| {r['stratum']} | `{t}` | {r['cat']} | "
                 f"{r['pS']:.3f} | {r['pT']:.3f} | {r['lr']:+.2f} | "
                 f"{r['relforce']:.3f} | {r['fratio']:.2f} |")
    L.append("")
    (out / "REPORT_zh.md").write_text("\n".join(L))
    print(f"wrote {out / 'REPORT_zh.md'}")


if __name__ == "__main__":
    main()
