# lh_rand_ctrl_20261203：LH 随机对照（第三轮）

回答 2026-12-03 计划第 1 问：两个规则臂（`lh_rule` / `lh_rule_rev`）恢复
teacher LL/HL 的效果相近，只说明**这两种选法**接近；"任取 190 个 LH 位置
都能恢复"仍是待验证解释。

## 设计

- HL 固定 FKL：与第二轮完全相同的 380 个位置。
- LH：在**同一批 380 个 LH 位置**内随机选 190 个 RKL，其余 FKL。
- 3 个独立随机 mask（种子 20261204/05/06）→ `lh_rand_s1/s2/s3`。
- 每臂训练位置、570:190 的损失数量与两个规则臂完全一致；
  `lh_rand_sX − lh_rule` 只差"按 p_T 选点 vs 随机选点"。
- 训练协议与前两轮一致：200 步 / lr 3e-6 / bs 64 / seed 0，
  权重写 `outputs/mixed_loss_3arm_20261202/lh_rand_sX/train/step_0200`。

三个 mask 的 LH-RKL 重叠：48 个位置在 3 个 mask 里都被选中、40 个从未被
选中（≈ 独立随机期望 47.5/47.5），即 mask 间确实不同。
`mask_summary.json` 里有每个 mask 的 RKL/FKL 组内平衡度（|SMD|≤0.23，
对比规则分组的 ±1.4–2.0）。

## 预注册检查（config.json `pre_registered`）

| # | 比较 | 回答的问题 |
|---|---|---|
| 1 | teacher LL 中 top-1 一致、base KL Q4/Q5 的 ΔRKL（`ll_strata_lh_rand_sX_vs_*`） | 随机 190 个 RKL 能否保住规则臂定位的那批位置？ |
| 2 | heldout / teacher 的 LH 局部 total Δ（`outputs/mixed_loss_3arm_20261202/analysis/`） | `lh_rule > lh_rand` 的增益相对随机分配有多大？ |
| 3 | 新题生成正确率（`outputs/downstream_eval_20261203/`，逐题配对 bootstrap） | 规则选点的局部收益能否迁移到任务？ |

判读：若随机臂也能恢复 teacher LL/HL 且生成指标不落后，则 `p_T(学生 top-1)`
只是"预测局部 KL 改善"的特征而非必需；若规则臂在预选生成指标上也优于
随机臂，再用新题 + 独立训练复现（acc@8 为主 / pass@8 为辅）。

## 运行

```bash
# 队列（训练 3 臂 + 5 项 eval + 9 臂 merge/analyze + 6 个 LL 分层
#       + 3 臂下游生成 + 8 臂逐题配对分析）
nohup bash tasks/lh_rand_ctrl_20261203/run_lh_rand.sh \
  > outputs/logs/lh_rand_ctrl_20261203/queue_stdout.log 2>&1 &

# 评测成功后自动关机（先 DRY_RUN 校验一遍）
DRY_RUN=1 bash scripts/analysis/auto_shutdown_after_lh_rand_20261203.sh
nohup bash scripts/analysis/auto_shutdown_after_lh_rand_20261203.sh \
  > outputs/logs/lh_rand_ctrl_20261203/auto_shutdown_stdout.log 2>&1 &
```

断点续跑：脚本对已有 checkpoint / eval 产物全部 SKIP，重跑即续。

## 产物

- 权重：`outputs/mixed_loss_3arm_20261202/lh_rand_sX/train/step_0200`
- KL 评测：`outputs/mixed_loss_3arm_20261202/eval/`（9 臂 merge）、
  `analysis/REPORT_zh.md`、`ll_strata_lh_rand_sX_lh_rule{,_rev}/`
- 下游：`outputs/downstream_eval_20261203/lh_rand_sX/`、更新后的
  `summary.csv` / `SUMMARY_zh.md`、`per_problem/REPORT_zh.md`（8 臂两两对照）
- 完成标志：`outputs/mixed_loss_3arm_20261202/QUEUE_DONE_LH_RAND_ALL`
