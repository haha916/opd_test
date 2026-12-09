"""Heavy vs non-heavy selection, fine-grained paired comparison (2026-12-07).

Pairs the mass_hi and mass_lo short-step arms position-by-position (same
loss, same step) and reports per domain / channel / stratum:
    d = Δ_hi − Δ_lo        (Δ = base − arm; d>0 => heavy training better)
plus each arm's better/worse fractions.

Domains: pool_hi (760 heavy positions), pool_lo (760 non-heavy),
pool_other (same trajectories, untrained), heldout_student,
heldout_teacher.  Strata as in analyze_shortstep_conflict_20261207.py.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC_POS = REPO / "tasks/mass_select_20261205/positions.npz"
POOL_FEAT = REPO / "outputs/mixed_loss_3arm_20261202/eval/pool_base_features.npz"

HT_EDGES = [0.0, 0.2, 0.5, 0.8, 1.0, 1.5, 3.0, np.inf]
PS1_EDGES = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]


def bin_label_list(edges):
    return [f"{edges[i]:g}-{edges[i+1]:g}" if np.isfinite(edges[i + 1])
            else f">={edges[i]:g}" for i in range(len(edges) - 1)]


def bin_idx(v, edges):
    idx = np.full(len(v), -1, dtype=np.int8)
    for i in range(len(edges) - 1):
        idx[(v >= edges[i]) & (v < edges[i + 1])] = i
    return idx


def load(f):
    with np.load(f) as d:
        return {k: d[k] for k in d.files}


def arm_keys(d):
    rk = [k for k in d if k.startswith("rkl_") and k != "rkl_base"]
    fk = [k for k in d if k.startswith("fkl_") and k != "fkl_base"]
    if len(rk) != 1 or len(fk) != 1:
        raise KeyError(f"cannot resolve arm keys in {list(d)}")
    return rk[0], fk[0]


def deltas(d):
    rk, fk = arm_keys(d)
    return (d["rkl_base"].astype(float) - d[rk].astype(float),
            d["fkl_base"].astype(float) - d[fk].astype(float))


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def pair_by_key(dh, dl, key_a="traj", key_b="pos"):
    kh = {(int(a), int(b)): i for i, (a, b) in
          enumerate(zip(dh[key_a], dh[key_b]))}
    kl = {(int(a), int(b)): i for i, (a, b) in
          enumerate(zip(dl[key_a], dl[key_b]))}
    keys = [k for k in kh if k in kl]
    return keys, np.array([kh[k] for k in keys]), \
        np.array([kl[k] for k in keys])


def row(loss, s, domain, ch, stype, sv, ah, al):
    d = ah - al
    mu, se = mean_se(d)
    return {"loss": loss, "step": s, "domain": domain, "channel": ch,
            "stratum_type": stype, "stratum": sv,
            "d": mu, "se": se, "n": int(len(d)),
            "hi_mean": float(ah.mean()),
            "hi_better": float((ah > 0).mean()),
            "hi_worse": float((ah < 0).mean()),
            "lo_mean": float(al.mean()),
            "lo_better": float((al > 0).mean()),
            "lo_worse": float((al < 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi-root",
                    default=str(REPO / "outputs/shortstep_conflict_20261207"))
    ap.add_argument("--lo-root",
                    default=str(REPO / "outputs/shortstep_loconflict_20261207"))
    args = ap.parse_args()
    hi_root = Path(args.hi_root)
    lo_root = Path(args.lo_root)
    out = hi_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    pz = np.load(SRC_POS)
    hi_set = {(int(t), int(p)) for t, p, f in
              zip(pz["traj"], pz["pos"], pz["mass_hi_760"].astype(bool)) if f}
    lo_set = {(int(t), int(p)) for t, p, f in
              zip(pz["traj"], pz["pos"], pz["mass_lo_760"].astype(bool)) if f}
    # pool strata maps
    pf = np.load(POOL_FEAT)
    pf_hs, pf_ht, pf_tm = pf["hs_base"], pf["ht_base"], pf["top1match_base"]
    pool_q, pool_tm = {}, {}
    QUAD = ["HH", "HL", "LH", "LL", "floor<0.2"]
    pz_hs, pz_ht, pz_r1 = pz["hs"], pz["ht"], pz["rkl1"]
    for i, (t, p) in enumerate(zip(pz["traj"], pz["pos"])):
        k = (int(t), int(p))
        hs, ht, r1 = float(pz_hs[i]), float(pz_ht[i]), float(pz_r1[i])
        if r1 > 0.2:
            q = 0 if (hs > 1 and ht > 1) else 1 if hs > 1 else \
                2 if ht > 1 else 3
        else:
            q = 4
        pool_q[k] = q
    for i, (t, p) in enumerate(zip(pf["traj"], pf["pos"])):
        pool_tm[(int(t), int(p))] = bool(pf_tm[i])

    losses = ["rkl", "fkl"]
    steps = [1, 2, 5]
    rows = []
    md = ["# 重位 vs 非重位 极细对比", "",
          "d = Δ_hi − Δ_lo(同位置配对;正 = 重位更好)。"
          "好/差 = 各臂自身 Δ>0 / Δ<0 的比例。", ""]

    for loss in losses:
        md += [f"## loss={loss}", "",
               "| step | 域 | 通道 | 分层 | d (mean±SE) | hi 均 | hi 好/差 | lo 均 | lo 好/差 | n |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for s in steps:
            # ---- pool ----------------------------------------------------
            fph = hi_root / f"eval/per_arm/pool_{loss}_s{s:03d}.npz"
            fpl = lo_root / f"eval/per_arm/pool_{loss}_s{s:03d}.npz"
            if fph.exists() and fpl.exists():
                dh, dl = load(fph), load(fpl)
                keys, ih, il = pair_by_key(dh, dl)
                drh, dfh = deltas(dh)
                drl, dfl = deltas(dl)
                doms = {
                    "pool_hi": np.array([k in hi_set for k in keys]),
                    "pool_lo": np.array([k in lo_set for k in keys]),
                    "pool_other": np.array(
                        [k not in hi_set and k not in lo_set for k in keys]),
                }
                quad = np.array([pool_q[k] for k in keys], dtype=np.int8)
                tm = np.array([pool_tm.get(k, False) for k in keys])
                strata_list = [("ALL", np.ones(len(keys), dtype=bool))]
                strata_list += [(f"quad={QUAD[i]}", quad == i)
                                for i in range(5)]
                strata_list += [(f"top1match={v}", tm == v) for v in (True, False)]
                for dname, dm in doms.items():
                    if not dm.any():
                        continue
                    for ch_all, dhv, dlv in (("rkl", drh[ih], drl[il]),
                                             ("fkl", dfh[ih], dfl[il])):
                        for sv, sm in strata_list:
                            m = dm & sm
                            if not m.any():
                                continue
                            r = row(loss, s, dname, ch_all, "stratum", sv,
                                    dhv[m], dlv[m])
                            rows.append(r)
                            md.append(
                                f"| {s} | {dname} | {ch_all} | {sv} | "
                                f"{r['d']:+.5f}±{r['se']:.5f} | "
                                f"{r['hi_mean']:+.5f} | {r['hi_better']:.1%}/"
                                f"{r['hi_worse']:.1%} | {r['lo_mean']:+.5f} | "
                                f"{r['lo_better']:.1%}/{r['lo_worse']:.1%} | "
                                f"{r['n']} |")
            # ---- heldout_student ----------------------------------------
            fhh = hi_root / f"eval/per_arm/holdout_pos_{loss}_s{s:03d}.npz"
            fhl = lo_root / f"eval/per_arm/holdout_pos_{loss}_s{s:03d}.npz"
            if fhh.exists() and fhl.exists():
                dh, dl = load(fhh), load(fhl)
                keys, ih, il = pair_by_key(dh, dl)
                drh, dfh = deltas(dh)
                drl, dfl = deltas(dl)
                ht = dh["ht_base"].astype(float)[ih]
                ps1 = dh["ps1_base"].astype(float)[ih]
                tm = dh["top1match_base"].astype(bool)[ih]
                strata_list = [("ALL", np.ones(len(keys), dtype=bool))]
                for name, v, edges in (("ht", ht, HT_EDGES),
                                       ("ps1", ps1, PS1_EDGES)):
                    codes = bin_idx(v, edges)
                    strata_list += [(f"{name}={sv}", codes == i)
                                    for i, sv in enumerate(bin_label_list(edges))]
                strata_list += [(f"top1match={v}", tm == v) for v in (True, False)]
                for ch_all, dhv, dlv in (("rkl", drh[ih], drl[il]),
                                         ("fkl", dfh[ih], dfl[il])):
                    for sv, sm in strata_list:
                        if not sm.any():
                            continue
                        r = row(loss, s, "heldout_student", ch_all,
                                "stratum", sv, dhv[sm], dlv[sm])
                        rows.append(r)
                        md.append(
                            f"| {s} | heldout_student | {ch_all} | {sv} | "
                            f"{r['d']:+.5f}±{r['se']:.5f} | "
                            f"{r['hi_mean']:+.5f} | {r['hi_better']:.1%}/"
                            f"{r['hi_worse']:.1%} | {r['lo_mean']:+.5f} | "
                            f"{r['lo_better']:.1%}/{r['lo_worse']:.1%} | "
                            f"{r['n']} |")
            # ---- heldout_teacher ----------------------------------------
            fth = hi_root / f"eval/per_arm/teacher_pos_{loss}_s{s:03d}.npz"
            ftl = lo_root / f"eval/per_arm/teacher_pos_{loss}_s{s:03d}.npz"
            if fth.exists() and ftl.exists():
                dh, dl = load(fth), load(ftl)
                keys, ih, il = pair_by_key(dh, dl, "row", "pos")
                drh, dfh = deltas(dh)
                drl, dfl = deltas(dl)
                ht = dh["ht_base"].astype(float)[ih]
                bid = dh["bench_id"][ih]
                strata_list = [("ALL", np.ones(len(keys), dtype=bool))]
                strata_list += [(f"bench={dh['benches'][b]}", bid == b)
                                for b in range(len(dh["benches"]))]
                codes = bin_idx(ht, HT_EDGES)
                strata_list += [(f"ht={sv}", codes == i)
                                for i, sv in enumerate(bin_label_list(HT_EDGES))]
                for ch_all, dhv, dlv in (("rkl", drh[ih], drl[il]),
                                         ("fkl", dfh[ih], dfl[il])):
                    for sv, sm in strata_list:
                        if not sm.any():
                            continue
                        r = row(loss, s, "heldout_teacher", ch_all,
                                "stratum", sv, dhv[sm], dlv[sm])
                        rows.append(r)
                        md.append(
                            f"| {s} | heldout_teacher | {ch_all} | {sv} | "
                            f"{r['d']:+.5f}±{r['se']:.5f} | "
                            f"{r['hi_mean']:+.5f} | {r['hi_better']:.1%}/"
                            f"{r['hi_worse']:.1%} | {r['lo_mean']:+.5f} | "
                            f"{r['lo_better']:.1%}/{r['lo_worse']:.1%} | "
                            f"{r['n']} |")
        md.append("")

    (out / "COMPARE_hi_vs_lo_zh.md").write_text("\n".join(md))
    fields = ["loss", "step", "domain", "channel", "stratum_type", "stratum",
              "d", "se", "n", "hi_mean", "hi_better", "hi_worse",
              "lo_mean", "lo_better", "lo_worse"]
    with open(out / "compare_detail.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out / "compare_detail.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {out/'COMPARE_hi_vs_lo_zh.md'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
