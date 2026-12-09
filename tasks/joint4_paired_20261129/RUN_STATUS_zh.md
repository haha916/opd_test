# 2026-11-29 joint4 paired 本机执行记录

- 机器：RTX 5090 32 GB，`/root/autodl-tmp` 50 GB，overlay 30 GB。
- 清理（更早任务的数据）：
  - `outputs/long_run_20261112/{rkl,dynamic_fkl}/step_*.npz`，保留
    `step_0001.npz` 与 `step_0500.npz`（旧分析脚本引用的 base / 500 步参考）；
  - `scripts/colab/unified_six_20261126/runs/`（11-26 旧实验 rollouts）；
  - `scripts/colab/unified_six_20261126.zip`、`scripts/colab/exploration_20261122_v2.zip`。
- **2026-11-29 用户确认 11-28 权重有备份后，删除 11-28 的 8 个
  `model.safetensors`**（`outputs/bal_quad_20261128/*/train/step_0200/` 6 个 +
  `/root/ckpts/bal_quad_20261128/*/train/step_0200/` 2 个，约 27.5 GB）；
  config / mask / metrics / eval 产物保留。清理后数据盘可用约 31 GB、overlay 约 14 GB。
- 存储分配（8 臂，全部保留权重）：
  - 数据盘：`hl_rkl`、`hl_fkl`、`lh_rkl`、`hh_rkl`、`hh_fkl`、`ll_rkl`、`ll_fkl`
  - overlay：`lh_fkl` → `/root/ckpts/bal_joint4_20261129/lh_fkl/train`；
    `outputs/bal_joint4_20261129/lh_fkl/train` 为软链
- 两阶段队列：
  - 阶段 1（`run_train_eval.sh`，PID 2837，13:16 启动）：HL/LH 4 臂 +
    4 臂 eval/merge/分析，完成写 `QUEUE_DONE`（20:42 完成）；
  - 阶段 2（`run_phase2_after_phase1.sh`，PID 3323）：检测到
    `QUEUE_DONE` 后启动 `run_train_eval_all8_phase2.sh`，训练并评测 HH/LL
    4 臂，然后用 `config_all8.json` 以 8 臂 merge 重跑分层 / teacher /
    paired 分析，完成写 `QUEUE_DONE_ALL8`。
- **完成后自动关机**：`scripts/analysis/auto_shutdown_after_joint4_20261129.sh`
  （PID 33289，2026-11-29 23:35 启动）。等待 `QUEUE_DONE_ALL8` 后校验：
  8 个 `step_0200/model.safetensors`、8 臂 × 5 类 per-arm eval、合并 eval
  npz 含 8 臂列、`heldout_stratified/SUMMARY_zh.md` + 8 个 arm summary、
  8 个 `teacher_quadrant/<arm>/REPORT_zh.md`、`paired_analysis/` 的
  REPORT/summary/CSV/4 个 per-position npz；并检查两个 queue 日志无
  `TRAIN FAILED|EVAL FAILED|MERGE rc≠0|ANALYZE rc≠0`。全部通过才执行
  `/usr/bin/shutdown -h now`；任何缺失或失败只写日志、不关机。
  日志：`outputs/logs/bal_joint4_20261129/auto_shutdown.log`。
- 训练设置：200 步 / lr 3e-6 / bs 64 / seed 0；11-28 单臂约 82 分钟。
- 监控：
  - `tail -f outputs/logs/bal_joint4_20261129/queue.log`
  - 单臂日志 `outputs/logs/bal_joint4_20261129/<arm>_train.log`
  - 完成标志 `outputs/bal_joint4_20261129/QUEUE_DONE`
- 队列（按顺序）：
  1. 训练 4 臂；
  2. 逐臂 pool / heldout / heldout-position / teacher / teacher-position；
  3. `merge_per_arm_evals.py`；
  4. `analyze_heldout_stratified.py`（按 joint4 flag）；
  5. `analyze_teacher_position_quadrants.py`（4 臂）；
  6. `analyze_joint4_paired.py`（同位置配对 + ANCOVA）。
