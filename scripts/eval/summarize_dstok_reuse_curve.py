#!/usr/bin/env python3
"""Summarize the dstok reuse-curve experiment into tables.

Reads ``<root>/kl/t<t>_{heldout,p0}.pt`` (per-token teacher-student stats;
model names F/a1/a2/a4/c1/c2/c4 relative to each fork) and
``<root>/acc/t<t>_<tag>.json`` and prints, per fork (old pool used t times):
KL(S||T) on the frozen M_t prefixes and on P0 itself, plus free-generation
accuracy at the matched cumulative budgets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

FORKS = (1, 2, 4, 8, 16)
SETS = ("heldout", "p0")
ROWS = ("F", "a1", "a2", "a4", "c1", "c2", "c4")
ROW_USES = {"F": 0, "a1": 1, "a2": 2, "a4": 4, "c1": 1, "c2": 2, "c4": 4}


def kl_means(pt_path: Path) -> dict[str, dict[str, float]]:
    out = torch.load(pt_path, map_location="cpu", weights_only=False)
    ht = out["teacher"]["H_T"]
    hi = ht >= 0.8
    res: dict[str, dict[str, float]] = {}
    for name, cols in out["models"].items():
        if name == "teacher":
            continue
        kl = cols["kl_ST"].float()
        res[name] = {
            "kl_st": float(kl.mean()),
            "kl_st_hient": float(kl[hi].mean()) if bool(hi.any()) else float("nan"),
            "h_s": float(cols["H_S"].float().mean()),
        }
    res["_meta"] = {"tokens": float(ht.numel()), "hient_tokens": float(hi.sum()),
                    "teacher_h": float(ht.mean())}
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    args = ap.parse_args()
    root = args.root

    accs: dict[str, dict] = {}
    for p in sorted((root / "acc").glob("*.json")):
        try:
            accs[p.stem] = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001
            print(f"[warn] unreadable acc json {p.name}: {e}")

    teacher_acc = accs.get("teacher", {}).get("acc")
    lines: list[str] = []
    csv_rows = ["fork,row,uses,kl_heldout,kl_heldout_delta,kl_heldout_drop_per_use,"
                "kl_p0,kl_p0_delta,kl_hient_heldout,h_s,acc,acc_delta"]

    for t in FORKS:
        ftag = f"t{t}"
        kl: dict[str, dict[str, dict[str, float]]] = {}
        for setname in SETS:
            pt = root / "kl" / f"{ftag}_{setname}.pt"
            if pt.exists():
                kl[setname] = kl_means(pt)
        if not kl:
            lines.append(f"\n== fork t={t}: (no KL results yet) ==")
            continue

        lines.append(f"\n== fork t={t} (old pool P0 used {t}x; "
                     f"heldout tokens={int(kl['heldout']['_meta']['tokens'])}, "
                     f"hi-ent={int(kl['heldout']['_meta']['hient_tokens'])}, "
                     f"teacher H={kl['heldout']['_meta']['teacher_h']:.4f}) ==")
        header = (f"  {'row':<5} {'uses':>4} {'heldout_KL':>11} {'d_KL':>9} "
                  f"{'drop/use':>9} {'p0_KL':>9} {'d_p0':>9} "
                  f"{'hiEnt_KL':>9} {'H_S':>7} {'acc':>7} {'d_acc':>7}")
        lines.append(header)
        base_kl = kl["heldout"].get("F", {}).get("kl_st")
        base_p0 = kl.get("p0", {}).get("F", {}).get("kl_st")
        base_acc = accs.get(f"{ftag}_F", {}).get("acc")
        for row in ROWS:
            e = kl["heldout"].get(row)
            if e is None:
                continue
            uses = ROW_USES[row]
            cells = [f"{row:<5} {uses:>4}"]
            kh = e["kl_st"]
            d = kh - base_kl if base_kl is not None else None
            per_use = (-d / uses) if (d is not None and uses > 0) else None
            cells.append(f"{kh:11.4f} {d:+9.4f} " if d is not None else f"{kh:11.4f} {'-':>9} ")
            cells.append(f"{per_use:+9.5f}" if per_use is not None else f"{'-':>9} ")
            p0e = kl.get("p0", {}).get(row)
            if p0e is not None:
                dp0 = p0e["kl_st"] - base_p0 if base_p0 is not None else None
                cells.append(f"{p0e['kl_st']:9.4f} {dp0:+9.4f}" if dp0 is not None
                             else f"{p0e['kl_st']:9.4f} {'-':>9}")
            else:
                cells.append(f"{'-':>9} {'-':>9}")
            his = e.get("kl_st_hient")
            cells.append(f"{his:9.4f}" if his == his else f"{'-':>9}")
            cells.append(f"{e['h_s']:7.4f}")
            acc = accs.get(f"{ftag}_{row}", {}).get("acc")
            if acc is not None:
                da = acc - base_acc if base_acc is not None else None
                cells.append(f"{100 * acc:7.2f} " + (f"{100 * da:+7.2f}" if da is not None else "      -"))
            else:
                cells.append("      -       -")
            lines.append(" ".join(cells))
            csv_rows.append(
                f"{t},{row},{uses},{kh},{d if d is not None else ''},"
                f"{per_use if per_use is not None else ''},"
                f"{p0e['kl_st'] if p0e is not None else ''},"
                f"{dp0 if (p0e is not None and dp0 is not None) else ''},"
                f"{his if his == his else ''},{e['h_s']},"
                f"{acc if acc is not None else ''},"
                f"{(acc - base_acc) if (acc is not None and base_acc is not None) else ''}"
            )
        if teacher_acc is not None:
            lines.append(f"  teacher reference acc: {100 * teacher_acc:.2f}")

    text = "\n".join(lines)
    print(text)
    (root / "summary.md").write_text(text + "\n")
    (root / "summary.csv").write_text("\n".join(csv_rows) + "\n")
    print(f"\n[summary] wrote {root}/summary.md and summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
