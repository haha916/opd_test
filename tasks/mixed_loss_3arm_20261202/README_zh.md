# mixed-loss 三臂实验（2026-12-02）：两象限共同更新、逐位置 RKL/FKL

## 1. 目的

joint4 八臂是“每个臂只训练一个象限、只用一个 loss”。本实验回答：当
**HL 和 LH 两类位置共同更新同一个学生**时，单臂里观察到的“按象限选方向”
的替换收益还能保留多少。

- 第三组（half）回答：按象限选方向，比象限内随便各半好多少；
- 第一、二组的差（benefit − reverse）回答：方向放反要付出多少代价；
- 与 joint4 单 loss 臂比：混合训练保留了多少单臂增益。

方向依据 joint4 八臂同位置配对结果：**benefit = HL→RKL、LH→FKL**
（teacher 同象限 cRKL(HL)=+0.147、cFKL(LH)=−0.249；heldout LH 上
FKL 臂连 RKL 也降得更多，cRKL=−0.022）。反向臂为对调后的分配。

## 2. 位置与分配

- 从 `bal_joint4_HL` / `bal_joint4_LH`（各 760，joint 4×4 RKL/FKL 匹配）中
  用固定随机种子各抽 **380** 个，共 **760** 个位置；三组完全共用。
- 抽样平衡（`summary.json`）：HL SMD RKL −0.008 / FKL −0.025；
  LH SMD RKL +0.020 / FKL +0.057；std ratio 0.956–1.039。
- 覆盖：HL 380 个位置在 56 条轨迹，LH 380 个在 58 条轨迹。

| arm | HL 380 | LH 380 | 每臂 loss 位置数 |
|---|---|---|---:|
| `benefit` | 全部 RKL | 全部 FKL | 760 |
| `reverse` | 全部 FKL | 全部 RKL | 760 |
| `half` | 190 RKL + 190 FKL | 190 RKL + 190 FKL | 760 |
| `double_fkl` | 全部 FKL | 全部 FKL | 760 |

`double_fkl` 是第四臂，提供两个只改一项的比较：
- `double_fkl − benefit`：HL 从 RKL 换成 FKL，LH 固定 FKL；
- `double_fkl − reverse`：LH 从 RKL 换成 FKL，HL 固定 FKL。

`half` 的 190/190 分配用固定种子（`seed_half=20261203`），位置清单见
`selected_positions.csv` 与 `positions_mixed.npz` 的 `mix_*` flag。

## 3. 训练与评测

与 joint4 一致：Qwen3-1.7B base、Qwen3-4B-Instruct-2507 teacher、
64 条固定轨迹、200 步、lr 3e-6、bs 64、seed 0、max_response 7168、
segment 2048、chunk 128。逐位置混合 loss 由
`--loss mixed --fkl-flag <flag>` 实现（`train_fixed_pool_position_mask_loss.py`）。
batch 内按 `total_sel`（760 中的 batch 部分）归一化，三臂尺度一致。

评测复用 joint4 流程：每臂单独跑 pool / heldout repl64 / teacher 轨迹
（整体 + 逐位置），再 `merge_per_arm_evals.py` 合并。

## 4. 运行

```bash
cd /root/autodl-tmp/OPSD_OnPolicyDistillation
REPO=$PWD \
PY=/root/miniconda3/envs/verl_opd/bin/python \
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B \
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
bash tasks/mixed_loss_3arm_20261202/run_train_eval.sh

# 第四臂：all-FKL（同一个 760 点）
bash tasks/mixed_loss_3arm_20261202/run_double_fkl.sh
```

断点续跑：训练跳过已有 `step_0200/model.safetensors` 的臂；评测跳过已有
per-arm 输出的阶段；`QUEUE_DONE` 为完成标志。

## 5. 输出

```
outputs/mixed_loss_3arm_20261202/
  benefit/train/step_0200/       (3.3 GB)
  reverse/train/step_0200/
  half/train/step_0200/
  double_fkl/train/step_0200/
  eval/per_arm/*                 (逐 arm 原始评测)
  eval/pool_position_kl.npz
  eval/holdout_position_kl.npz
  eval/teacher_position_kl.npz
  eval/holdout_repl64.json
  eval/teacher_eval_kl.json
  analysis/REPORT_zh.md          (主报告)
  analysis/summary.json
  analysis/per_arm.csv
  analysis/contrasts.csv
  analysis/retention.csv
  analysis/quadrant_contrib.csv
  analysis/direction_retention.csv
  QUEUE_DONE
  QUEUE_DONE_DOUBLE_FKL
```

日志：`outputs/logs/mixed_loss_3arm_20261202/`。

## 6. 分析口径

`scripts/analysis/analyze_mixed_loss_3arm.py`：

- Δ = KL(base) − KL(arm)，正值 = 更接近教师；total = RKL + FKL；
- 配对差：`benefit − reverse`、`benefit − half`、`half − reverse`，
  逐位置配对，按轨迹（pool/heldout）或 row（teacher）做 cluster
  bootstrap 95% CI；
- 分层：pool in-sample 760 / HL 380 / LH 380 / 其余 pool 位置；
  heldout 与 teacher 按 full-vocab 熵象限 HH/HL/LH/LL；
- 保留率：mixed arm 的 Δ ÷ joint4 单 loss 参考臂在同一批/同一象限位置上的 Δ
  （HL 用 `hl_rkl`/`hl_fkl`，LH 用 `lh_rkl`/`lh_fkl`）。
- 象限贡献：每个 contrast 的总体平均差拆成 `mean_q × n_q / n_total`，
  输出 `quadrant_contrib.csv`（heldout/teacher 按 HH/HL/LH/LL，
  pool 按 train_HL380/train_LH380/pool_other）。
- 方向净差保留：`direction_retention.csv`，混合臂净差 ÷ 单臂净差；
  HL 用 `reverse−benefit` vs `hl_fkl−hl_rkl`，LH 用
  `benefit−reverse` vs `lh_fkl−lh_rkl`。
- 第四臂后新增 `double_fkl−benefit`、`double_fkl−reverse` 的只改一项比较。

## 7. 注意

- 三臂在**同一个 760 点集合**上训练，逐位置 loss 分配不同；位置集合与
  joint4 的 760 不是同一批，不能把“混合臂 vs joint4 单臂”的差全部归因于
  混合训练——单臂在每象限有 760 个位置，本实验每象限只有 380 个。
- pool 的“非训练位置”仍共享训练轨迹，不是独立泛化；独立泛化看 heldout。
- teacher 轨迹幅度通常远小于 student 轨迹，方向一致性比绝对幅度更重要。
- 本轮为腾空间删除了 joint4 的 `hh_rkl`/`hh_fkl`/`ll_rkl`/`ll_fkl`
  四个 `model.safetensors`（约 13.2 GB，清单见
  `outputs/logs/mixed_loss_3arm_20261202/deleted_weights_manifest_20261202.txt`）；
  `hl_rkl`/`hl_fkl`/`lh_rkl`/`lh_fkl` 权重、全部 eval npz 与报告保留。
