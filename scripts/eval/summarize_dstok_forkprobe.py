#!/usr/bin/env python3
"""Summarize the dstok fork-probe experiment into tables.

Reads ``<root>/acc/*.json`` (free-generation accuracy, tags ``<fork>_<arm>``)
and ``<root>/kl/<fork>_<set>.pt`` (per-token teacher-student stats from
analyze_teacher_eval_token_probabilities.py; model names match the acc tag
suffixes) and prints, per fork, KL(S||T) on each frozen prefix set plus the
held-out free-generation accuracy for the fork model and every arm probe
checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

FORKS = ("mid", "early", "late")
SETS = ("heldout", "apool", "bpool", "cpool")
FORK_STEP = {"mid": 30, "early": 15, "late": 45}
FORK_DESC = {
    "mid": "mid fork (stage-1 rerun step30, ~= original dstok M0; S30 row = original M0 drift diagnostic)",
    "early": "early fork (stage-1 rerun step15)",
    "late": "late fork (stage-1 rerun step45)",
}
MODEL_ORDER = ("F", "S30")


def kl_mean(pt_path: Path) -> dict[str, dict[str, float]]:
    out = torch.load(pt_path, map_location="cpu", weights_only=False)
    ht = out["teacher"]["H_T"]
    hi = ht >= 0.8
    res: dict[str, dict[str, float]] = {}
    for name, cols in out["models"].items():
        kl = cols["kl_ST"].float()
        res[name] = {
            "kl_st": float(kl.mean()),
            "kl_st_hient": float(kl[hi].mean()) if bool(hi.any()) else float("nan"),
            "kl_ts": float(cols["kl_TS"].float().mean()),
            "h_s": float(cols["H_S"].float().mean()),
        }
    res["_n_tokens"] = {"kl_st": float(ht.numel()), "kl_st_hient": float(hi.sum())}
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

    kls: dict[tuple[str, str], dict] = {}
    for p in sorted((root / "kl").glob("*.pt")):
        fork, _, setname = p.stem.partition("_")
        try:
            kls[(fork, setname)] = kl_mean(p)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] unreadable kl pt {p.name}: {e}")

    lines: list[str] = []
    csv_rows = ["fork,model,step," + ",".join(f"kl_{s}" for s in SETS) + ",kl_hient_heldout,acc,d_acc"]
    teacher_acc = accs.get("teacher", {}).get("acc")

    for fork in FORKS:
        fork_kls = {s: kls.get((fork, s)) for s in SETS}
        entries: dict[str, dict] = {}
        for setname, pt in fork_kls.items():
            if pt is None:
                continue
            for name, stats in pt.items():
                if name.startswith("_") or name == "teacher":
                    continue
                entries.setdefault(name, {})["step"] = (
                    FORK_STEP[fork] if name == "F" else (30 if name == "S30" else int(re.search(r"(\d+)$", name).group(1)))
                )
                entries[name].setdefault("kls", {})[setname] = stats["kl_st"]
                if setname == "heldout":
                    entries[name]["kl_hient"] = stats["kl_st_hient"]
        for tag, res in accs.items():
            if not tag.startswith(f"{fork}_"):
                continue
            name = tag.removeprefix(f"{fork}_")
            entries.setdefault(name, {})["step"] = (
                FORK_STEP[fork] if name == "F" else int(re.search(r"(\d+)$", name).group(1))
            )
            entries[name]["acc"] = res["acc"]

        lines.append(f"\n== {FORK_DESC[fork]} ==")
        if not entries:
            lines.append("  (no results yet)")
            continue
        base_acc = entries.get("F", {}).get("acc")

        def sort_key(name: str) -> tuple[int, int]:
            if name in MODEL_ORDER:
                return (0, MODEL_ORDER.index(name))
            return (1, entries[name].get("step", 0))

        header = (
            f"  {'model':<8} {'step':>4} "
            + " ".join(f"{s + '_KL':>10}" for s in SETS)
            + f" {'hiEnt_KL':>9} {'acc':>7} {'d_acc':>7}"
        )
        lines.append(header)
        for name in sorted(entries, key=sort_key):
            e = entries[name]
            cells = [f"{e['kls'][s]:10.4f}" if s in e.get("kls", {}) else f"{'-':>10}" for s in SETS]
            his = e.get("kl_hient")
            his_s = f"{his:9.4f}" if his is not None else "         -"
            acc = e.get("acc")
            acc_s = f"{100 * acc:7.2f}" if acc is not None else "      -"
            d_s = (
                f"{100 * (acc - base_acc):+7.2f}"
                if acc is not None and base_acc is not None
                else "      -"
            )
            lines.append(
                f"  {name:<8} {e.get('step', -1):>4} " + " ".join(cells) + f" {his_s} {acc_s} {d_s}"
            )
            csv_rows.append(
                f"{fork},{name},{e.get('step', -1)},"
                + ",".join(str(e.get("kls", {}).get(s, "")) for s in SETS)
                + f",{e.get('kl_hient', '')},{acc if acc is not None else ''},"
                f"{(acc - base_acc) if (acc is not None and base_acc is not None) else ''}"
            )

        if teacher_acc is not None and fork == "mid":
            lines.append(f"  teacher reference acc: {100 * teacher_acc:.2f}")
        ntok = (fork_kls.get("heldout") or {}).get("_n_tokens")
        if ntok:
            lines.append(
                f"  heldout prefix tokens: {int(ntok['kl_st'])} (high-ent H_T>=0.8: {int(ntok['kl_st_hient'])})"
            )

    text = "\n".join(lines)
    print(text)
    (root / "summary.md").write_text(text + "\n")
    (root / "summary.csv").write_text("\n".join(csv_rows) + "\n")
    print(f"\n[summary] wrote {root}/summary.md and summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
