# joint4 paired：同一批位置上 RKL vs FKL（2026-11-29）

## 1. 目的

11-28 的 8 臂主实验里，RKL 臂和 FKL 臂用的是**两套不同位置**
（`bal_rkl_match_*` vs `bal_fkl_match_*`，重叠只有 17–60%），
所以 “HL→RKL、LH→FKL” 只能算组间比较，无法排除“位置本身不同”的混淆。

本任务在 `bal_joint4_{HL,LH}`（二维分桶联合匹配，每象限 760 个位置）上，
让 **RKL 与 FKL 使用完全相同的 flag**，做严格的同位置配对比较：

- `hl_rkl` 与 `hl_fkl` 共用 `bal_joint4_HL`（N=760）
- `lh_rkl` 与 `lh_fkl` 共用 `bal_joint4_LH`（N=760）

训练设置与 11-28 完全一致：200 步、lr 3e-6、bs 64、seed 0，
同一 `selected_64.json`、同一 base / teacher。

## 2. 文件

| 文件 | 说明 |
|---|---|
| `positions.npz` | 复制自 `tasks/balanced_quadrants_20261128/positions.npz`，含 `bal_joint4_*` flag |
| `pool_positions.npz` | 复制自 11-28 任务，pool 逐位置特征 |
| `selected_64.json` / `selected_repl_64.json` | 训练 / heldout 轨迹选择（与 11-28 相同） |
| `config.json` | 阶段 1 的 4 个 arm：`{HL,LH} × {RKL,FKL}`，`flag` 为 `bal_joint4_*` |
| `config_all8.json` | 最终 8 个 arm：`{HH,HL,LH,LL} × {RKL,FKL}`，阶段 2 merge/分析用 |
| `run_train_eval.sh` | 阶段 1：训练 HL/LH 4 臂 + 逐臂评测 + merge + 分层 + paired 分析 |
| `run_train_eval_all8_phase2.sh` | 阶段 2：训练 HH/LL 4 臂，然后 8 臂 merge + 全部分析 |
| `run_phase2_after_phase1.sh` | 等待 `QUEUE_DONE` 后自动启动阶段 2 |
| `README_zh.md` | 本文件 |

**注意**：`config.json` 的 flag 必须是 `bal_joint4_*`。
`analyze_heldout_stratified.py` 用 config 里的 flag 取训练位置做 kNN / KL 分位参考；
沿用旧的 `bal_rkl_match_*` 会拿错训练集。

## 3. 运行

```bash
cd /root/autodl-tmp/OPSD_OnPolicyDistillation
REPO=$PWD \
PY=/root/miniconda3/envs/verl_opd/bin/python \
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B \
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
bash tasks/joint4_paired_20261129/run_train_eval.sh
```

断点续跑：训练阶段跳过已有 `step_0200/model.safetensors` 的 arm；
eval 阶段跳过已有 per-arm 输出的阶段。

## 4. 输出

```
outputs/bal_joint4_20261129/
  hl_rkl/train/step_0200/          (数据盘)
  hl_fkl/train/step_0200/          (数据盘)
  lh_rkl/train/step_0200/          (数据盘)
  lh_fkl/train/step_0200/          (overlay /root/ckpts/bal_joint4_20261129/)
  eval/per_arm/*                   (逐 arm 原始评测)
  eval/pool_position_kl.npz
  eval/holdout_repl64.json
  eval/holdout_position_kl.npz
  eval/teacher_eval_kl.json
  eval/teacher_eval_summary.md
  eval/teacher_position_kl.npz
  eval/holdout_summary.md
  heldout_stratified/              (同 11-28 的分层口径)
  teacher_quadrant/<arm>/          (教师逐位置局部报告)
  paired_analysis/                 (本任务新增)
    REPORT_zh.md
    summary.json
    paired_overall.csv
    paired_by_eval_quadrant.csv
    paired_by_base_kl_quintile.csv
    paired_by_benchmark.csv
    ancova.csv
    heldout_per_position_<pair>.npz
  QUEUE_DONE
```

日志：`outputs/logs/bal_joint4_20261129/`
（`queue.log`、`<arm>_train.log`、`pool_*.log`、`holdout_*.log`、
`teacher_*.log`、`merge_evals.log`、`analyze_*.log`）。

## 5. paired 分析口径

`scripts/analysis/analyze_joint4_paired.py`：

- 逐位置 `dKL_arm = KL_base − KL_arm`；
- 配对差 `cRKL = dRKL_RKL臂 − dRKL_FKL臂`（>0：RKL 臂把 RKL 降得更多），
  `cFKL = dFKL_RKL臂 − dFKL_FKL臂`（<0：FKL 臂把 FKL 降得更多）；
- 数据源：pool 训练位置（in-sample）、heldout repl64、teacher 轨迹；
- 分层：base 熵象限、base RKL/FKL/total KL 五分位、teacher benchmark；
- ANCOVA：`contrast ~ 1 + base RKL + base FKL`（或 total KL），HC1 稳健标准误。

判读：方向匹配假设预测 HL 同象限 `cRKL>0`、LH 同象限 `cFKL<0`；
以 heldout / teacher 为准，pool in-sample 只作 fit 检查。

## 6. 范围、存储与磁盘

- 任务设计默认 HL/LH 4 臂；用户确认 11-28 权重有备份后，已删除 11-28 的
  8 个 `model.safetensors`（约 27.5 GB），扩展为 **8 臂全部训练并保留权重**。
- 开跑前还删除了更早任务的数据：`long_run_20261112` 的中间 step npz
  （保留 `step_0001` / `step_0500` 参考）、`scripts/colab/unified_six_20261126/runs`、
  两个旧 zip。
- 存储：阶段 1 的 `hl_rkl`/`hl_fkl`/`lh_rkl` 写数据盘，`lh_fkl` 写 overlay
  （`/root/ckpts/bal_joint4_20261129/lh_fkl/train`，
  `outputs/bal_joint4_20261129/lh_fkl/train` 为软链）；阶段 2 的
  `hh_rkl`/`hh_fkl`/`ll_rkl`/`ll_fkl` 全部写数据盘。
