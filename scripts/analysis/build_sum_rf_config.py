#!/usr/bin/env python
"""Build the round-4 sum-loss arm config (sum_rkl_fkl_20261203).

Round-4 question (user 2026-12-03): every one of the SAME 760 positions gets
BOTH divergences at once — ``--loss rkl_fkl`` with ``fkl_alpha=1.0``, i.e.
``loss_pos = RKL + FKL`` per position.  One arm, protocol otherwise identical
to rounds 1-3 (200 steps / lr 3e-6 / bs 64 / seed 0).

Clean contrasts after the merge:
  sum_rkl_fkl - double_fkl : adding RKL everywhere on top of all-FKL
  sum_rkl_fkl - reverse    : vs the 380-RKL flipped assignment
  sum_rkl_fkl - lh_rule    : vs the 190-RKL p_T rule

Outputs (written to --out-dir)
------------------------------
config.json          all 10 arms (9 carried over + sum_rkl_fkl) + pre_registered
positions_mixed.npz  verbatim copy of the parent task's file (the merged-arm
                     analyzer hard-codes this name in --task-dir)
README_zh.md

Example
-------
  python -I scripts/analysis/build_sum_rf_config.py \
    --out-dir tasks/sum_rkl_fkl_20261203
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PARENT = REPO / "tasks/lh_rand_ctrl_20261203"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO / "tasks/sum_rkl_fkl_20261203"))
    ap.add_argument("--parent", default=str(PARENT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parent = Path(args.parent)

    cfg = json.load(open(parent / "config.json"))
    arms = dict(cfg["arms"])
    if "sum_rkl_fkl" not in arms:
        arms["sum_rkl_fkl"] = {
            "model": "sum_rkl_fkl",
            "flag": "mix_common_760",
            "fkl_flag": None,
            "loss": "rkl_fkl",
            "fkl_alpha": 1.0,
            "assignment": "every one of the 760 positions gets RKL + FKL (plain sum)",
            "counts": {"HL_rkl": 380, "HL_fkl": 380, "LH_rkl": 380, "LH_fkl": 380},
            "purpose": ("round-4: both divergences at every position; "
                        "sum_rkl_fkl - double_fkl isolates adding RKL "
                        "everywhere on top of all-FKL"),
        }
    new_cfg = dict(cfg)
    new_cfg["task"] = out_dir.name
    new_cfg["parent_task"] = parent.name
    new_cfg["arms"] = arms
    new_cfg["pre_registered"] = {
        "check1_vs_double_fkl": ("sum - double_fkl：在 760 点全 FKL 上再加 RKL，"
                                 "heldout/teacher total 与分象限 Δ 是涨还是跌"
                                 "（方向 trade-off 的直接检验）"),
        "check2_metric_specialization": ("teacher 轨迹上 sum 臂是否同时拿到"
                                         " RKL 与 FKL 改善，还是被某一侧主导"
                                         "（对照单臂的 metric 专精现象）"),
        "check3_downstream": ("下游 acc@8/pass@8 与其他臂的逐题配对差；"
                              "按现有检测力（CI 半宽 ±5pp）预期测不出，"
                              "仅作记录"),
        "confound_loss_scale": ("sum 臂的平均 loss ≈5.0，约为 double_fkl"
                                "（2.73）的 1.8 倍：同 lr/步数下梯度更强。"
                                "所有历史臂之间尺度本就不等（analyzer 有"
                                " loss-scale 表），比较时读该表"),
        "decision": ("若 sum 在 heldout/teacher 局部也不优于 double_fkl，"
                     "则'RKL 的信息量'在位置级不可加；若局部有增益，"
                     "再看它是否是首个传导到下游的分配方式"),
    }

    with open(out_dir / "config.json", "w") as f:
        json.dump(new_cfg, f, indent=2, ensure_ascii=False)

    src_mixed = parent / "positions_mixed.npz"
    if src_mixed.exists():
        shutil.copy2(src_mixed, out_dir / "positions_mixed.npz")

    readme = f"""# sum_rkl_fkl_20261203：逐位置 RKL+FKL 求和（第四轮）

问题（用户 2026-12-03）：同一批 760 个位置，**每个位置同时用 RKL 和 FKL**
（`--loss rkl_fkl`，`fkl_alpha=1.0`，即逐位置 `RKL + FKL` 求和）。
协议与前几轮完全一致：200 步 / lr 3e-6 / bs 64 / seed 0，位置仍用
`mix_common_760`。单臂，权重写
`outputs/mixed_loss_3arm_20261202/sum_rkl_fkl/train/step_0200`。

## 干净对照（merge 后）

- `sum_rkl_fkl − double_fkl`：全 FKL 上每个位置再加 RKL。
- `sum_rkl_fkl − reverse`：对 380-RKL 的翻转分配。
- `sum_rkl_fkl − lh_rule`：对 190-RKL 的 p_T 规则。

## 已知混淆

平均 loss ≈5.0，约为 `double_fkl`（2.73）的 1.8 倍——同 lr/步数下梯度更强。
历史各臂之间尺度本就不等，analyzer 的 loss-scale 表按臂列出，比较时一起读。

## 运行（在 LH 随机对照完成之后）

```bash
# 等待 QUEUE_DONE_LH_RAND_ALL 后自动启动
nohup bash tasks/sum_rkl_fkl_20261203/run_after_lh_rand.sh \\
  > outputs/logs/sum_rkl_fkl_20261203/chain_stdout.log 2>&1 &

# 单独启动（不经等待）
PY=/root/miniconda3/envs/verl_opd/bin/python \\
  nohup bash tasks/sum_rkl_fkl_20261203/run_sum_rkl_fkl.sh \\
  > outputs/logs/sum_rkl_fkl_20261203/queue_stdout.log 2>&1 &
```

产物：10 臂 merge（`outputs/mixed_loss_3arm_20261202/eval/`）、
`analysis/REPORT_zh.md`、`ll_strata_sum_rkl_fkl_*`、下游
`outputs/downstream_eval_20261203/sum_rkl_fkl/`、9 臂
`per_problem/REPORT_zh.md`。完成标志 `QUEUE_DONE_SUM_RF`。
"""
    (out_dir / "README_zh.md").write_text(readme)
    print(json.dumps({"out_dir": str(out_dir),
                      "n_arms": len(arms),
                      "new_arm": "sum_rkl_fkl"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
