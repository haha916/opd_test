# 轨迹探针报告（sum_rkl_fkl 快照重训 + cos 曲线 + Δθ 投影）

日期：2026-12-04 深夜。数据：`traj_summary.csv`（cos 曲线）、`traj_projections.csv`
（Δθ 投影）、`traj_positions.csv`（逐位置）。6 模型 = base / 重训 0050/0100/0150/0200
/ 原版 0200（软链复现校验），192 位置 × 12 strata，seed 0。

## 结论 A：cos 曲线 —— V 形假说被否定，改为"快速溶解"

LH|match=1|trained（base 上唯一偏离层，median）：

| t=0 | t=50 | t=100 | t=150 | t=200 | 原版200 |
|---|---|---|---|---|---|
| 0.53 | **0.74** | **0.90** | 0.85 | 0.89 | 0.91 |

- **无 V 形**：偏离不是先加深再恢复，而是**在头 50-100 步内直接溶解**（0.53→0.90）
- 全程无训练诱生冲突：frac_neg 各层各时刻 ≤12.5%（LL|m1 噪声层），无增长
- 其余 strata 各时刻稳定在 0.79-0.99 区间，无趋势
- HL|match=1|trained 聚合值缓降（0.92→0.37@150→0.69@200）：收敛伪影（训练位
  KL 残差≈0 后梯度方向失去定义），与 t200 两点分析的结论一致
- 机制复盘：sum 臂早期 RKL 收尖占主导（metrics: rkl_sel 2.31→0.74@60），
  student 快速离开"软态偏离带"→ 偏离消失。**方向冲突不累积，训练自己溶解它**

## 结论 C：复现校验通过

重训 step_0200 vs 原版 step_0200 的逐层 median cos 吻合（LH|m1|trained 0.893 vs
0.912；HH|m1|other 0.850 vs 0.849；HL|m1|other 0.939 vs 0.962）→ 重训轨迹可信。

## 结论 B：Δθ 投影 —— 方法学不敏感（设计缺陷，需重设计）

逐 stratum 原始梯度对 Adam 训练位移的 cos 全部 |cos|≤0.025（噪声地板）：
1. 训练 batch 从 760 全局采样，单 stratum 梯度只贡献位移的 ~1/12（稀释）
2. Adam 逐坐标归一化 → 位移方向系统偏离原始梯度方向
3. 部分 stratum 的 16 位置梯度互相抵消，Σg 本身接近零（refnorm 过滤后 120/240 行有效）

RKL vs FKL 的相对差异 ±0.01-0.03，无一致信号。**要回答"位移跟谁"需要**：
full-batch（760 混合）梯度作参照 + Adam 条件化方向（m/√v）+ 或逐坐标位移的
符号一致率。本次设计不支持该结论，勿引用。

## 文件

- `traj_summary.csv` — 每 snapshot × stratum 的 cos 曲线
- `traj_projections.csv` — 240 行投影明细（dnorm/refnorm 过滤后 120 行有效）
- `traj_positions.csv` — 1152 行逐位置记录
- 关联：`../logit_conflict/`（logit 冲突探针，同批产出）、memory
  `rkl-fkl-conflict-signs-20261204`
