# 2026-11-28 本机执行记录

- 机器：RTX 5090 32 GB，`/root/autodl-tmp` 50 GB。
- 启动：2026-11-28 12:14（`run_train_eval.sh`，200 步 / lr 3e-6 / bs 64 / seed 0）。
- 启动前删除了 11-27 的 9 个旧 `step_0200` 权重（7 个在数据盘，2 个在 overlay）；
  只删权重，各 run 的 `config.json` / `mask.json` / `metrics.jsonl` 保留。
  清单：`outputs/logs/bal_quad_20261128/deleted_weights_manifest_20261128.txt`。
- 存储分配（数据盘清理后 25.1 GiB 可用，overlay 10.0 GiB 可用）：
  - 数据盘：`hh_rkl, hh_fkl, hl_rkl, hl_fkl, lh_rkl, lh_fkl`（6 × ~3.2 GiB）
  - overlay：`ll_rkl, ll_fkl` → `/root/ckpts/bal_quad_20261128/ll_{rkl,fkl}/train`
  - 软链：`outputs/bal_quad_20261128/ll_{rkl,fkl}/train`
- 监控：
  - `tail -f outputs/logs/bal_quad_20261128/queue.log`
  - 单臂训练日志：`outputs/logs/bal_quad_20261128/<arm>_train.log`
  - eval / analyze：`outputs/logs/bal_quad_20261128/eval_*.log`、`merge_evals.log`、
    `analyze_heldout_stratified.log`、`analyze_teacher_<arm>.log`
  - 完成标志：`outputs/bal_quad_20261128/QUEUE_DONE`
- 断点续跑：训练阶段会跳过已有 `step_0200/model.safetensors` 的 arm，
  eval 阶段会跳过已有 per-arm 输出；重新执行同一命令即可。
- **eval 改为逐 arm（2026-11-28 15:05）**：原脚本把 base + 8 arms + teacher
  同时加载（≈39 GB），32 GB 卡会 OOM。现在每个 arm 单独跑
  `base + arm`（pool / heldout / heldout-position / teacher / teacher-position），
  再由 `merge_per_arm_evals.py` 合并成原文件名：
  - `eval/pool_position_kl.npz`
  - `eval/holdout_repl64.json` + `eval/holdout_position_kl.npz`
  - `eval/teacher_eval_kl.json` + `eval/teacher_position_kl.npz`
  - `eval/teacher_eval_summary.md`、`eval/holdout_summary.md`
  - 每个 arm 另有 `eval/per_arm/*_<arm>.*` 原始文件
  - 教师逐位置局部报告：`teacher_quadrant/<arm>/REPORT_zh.md`
- 注意：逐 arm 评测每个阶段都会单独加载一次 teacher，总 eval 时间比
  一次性加载长约 1.5–2 倍；这是 32 GB 显存下的必要取舍。
- **完成后自动关机**：`scripts/analysis/auto_shutdown_after_bal_quad_20261128.sh`
  在后台等待 `QUEUE_DONE`，并验证 5 个合并评测文件、8 个 per-arm 的
  pool/holdout/teacher（整体+逐位置）文件、`heldout_stratified/SUMMARY_zh.md`
  和 8 个 `teacher_quadrant/<arm>/REPORT_zh.md` 都存在，且 `queue.log`
  没有 `TRAIN FAILED` / `EVAL FAILED` / `MERGE rc≠0`；全部通过才执行
  `/usr/bin/shutdown -h now`。任何检查失败只写日志、不关机。
  日志：`outputs/logs/bal_quad_20261128/auto_shutdown.log`。
