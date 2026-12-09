# sum_rkl_fkl_20261203：逐位置 RKL+FKL 求和（第四轮）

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
nohup bash tasks/sum_rkl_fkl_20261203/run_after_lh_rand.sh \
  > outputs/logs/sum_rkl_fkl_20261203/chain_stdout.log 2>&1 &

# 单独启动（不经等待）
PY=/root/miniconda3/envs/verl_opd/bin/python \
  nohup bash tasks/sum_rkl_fkl_20261203/run_sum_rkl_fkl.sh \
  > outputs/logs/sum_rkl_fkl_20261203/queue_stdout.log 2>&1 &
```

产物：10 臂 merge（`outputs/mixed_loss_3arm_20261202/eval/`）、
`analysis/REPORT_zh.md`、`ll_strata_sum_rkl_fkl_*`、下游
`outputs/downstream_eval_20261203/sum_rkl_fkl/`、9 臂
`per_problem/REPORT_zh.md`。完成标志 `QUEUE_DONE_SUM_RF`。
