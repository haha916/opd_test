#!/usr/bin/env python
"""Per-bench RKL/FKL reductions from a merged bench-student position npz.

Traj blocks are concatenated aime24(120) / aime25(120) / amc23(160), so bench
labels come from the traj index ranges recorded at collection time.
"""
import argparse
import json

import numpy as np

BOUNDS = [("aime24", 0, 120), ("aime25", 120, 240), ("amc23", 240, 400)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    traj = d["traj"]
    names = sorted(k[4:] for k in d.files if k.startswith("rkl_"))
    base = names[0]

    out = {"npz": args.npz, "base": {}, "arms": {}}
    for name in names:
        rec = {}
        for bench, lo, hi in BOUNDS:
            m = (traj >= lo) & (traj < hi)
            rec[bench] = {"rkl": float(d[f"rkl_{name}"][m].mean()),
                          "fkl": float(d[f"fkl_{name}"][m].mean()),
                          "n_pos": int(m.sum())}
        if name == base:
            out["base"] = rec
        else:
            out["arms"][name] = rec

    # reductions vs base
    md = ["| arm | " + " | ".join(f"{b} ΔRKL / ΔFKL" for b, _, _ in BOUNDS) + " |",
          "|---|" + "---:|" * len(BOUNDS) + "|"]
    for arm, rec in out["arms"].items():
        cells = []
        for bench, _, _ in BOUNDS:
            br = out["base"][bench]
            dr = (br["rkl"] - rec[bench]["rkl"]) / br["rkl"]
            df = (br["fkl"] - rec[bench]["fkl"]) / br["fkl"]
            cells.append(f"{dr:+.1%} / {df:+.1%}")
        md.append(f"| {arm} | " + " | ".join(cells) + " |")
    base_cells = [f"{out['base'][b]['rkl']:.3f} / {out['base'][b]['fkl']:.3f}"
                  for b, _, _ in BOUNDS]
    md.insert(2, f"| base（绝对 RKL/FKL） | " + " | ".join(base_cells) + " |")
    text = "\n".join(md)
    print(text)
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    json_path = args.npz.replace(".npz", "_bybench.json")
    json.dump(out, open(json_path, "w"), indent=1)
    print(f"saved {json_path}")


if __name__ == "__main__":
    main()
