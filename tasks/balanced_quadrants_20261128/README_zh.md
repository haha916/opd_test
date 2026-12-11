# 平衡版 4 象限 × {RKL, FKL} 实验（2026-11-28）

> 结果汇总：`outputs/bal_quad_20261128/REPORT_zh.md`（2026-11-29 生成）。

## 1. 要解决的问题

原来的 4 象限 × 2 loss 实验里，四个象限的位置数和 KL 大小差异很大：

| 象限 | 原 n | RKL 均值 | FKL 均值 |
|---|---:|---:|---:|
| HH（H_S>1, H_T>1） | 4,480 | 1.507 | 1.604 |
| HL（H_S>1, H_T<1） | 2,250 | 2.182 | 1.226 |
| LH（H_S<1, H_T>1） | 2,889 | 1.496 | 3.530 |
| LL（H_S<1, H_T<1） | 9,402 | 1.534 | 1.578 |

直接比较会被“位置数”和“训练 KL 大小”混淆。本任务把每个象限固定为 **1,400** 个位置，并且**按 loss 匹配 KL**：

- RKL 臂：按 RKL 分布匹配（4 个等宽 log bin，SMD≈0.04）。
- FKL 臂：按 FKL 分布匹配（10 个分位 bin，SMD≈0.04）。

### 为什么不做“同一位置换 loss”

同时匹配 RKL 和 FKL 只能取两者交集，N 会从 1,400 掉到 760（4×4 联合匹配），而且 FKL 仍有 SMD≈0.24 的残差；这等于没有真正消除 FKL 侧的混淆。因此：

- **主实验**：分 loss 匹配，N=1,400。
- **可选配对检查**：`bal_joint4_*`，N=760，只建议在 HL/LH 两个象限做 RKL vs FKL 的 paired 稳健性检查。

## 2. 本目录文件

| 文件 | 说明 |
|---|---|
| `positions.npz` | 86,803 个 pool 位置；含 `traj, pos, hs, ht, rkl1, rkl, fkl` 和所有 flag |
| `summary.json` | 匹配设计、bin edges、每象限配额、均值、SMD |
| `config.json` | 8 个 arm 的映射（model 列名 / flag / loss / quadrant） |
| `selected_64.json` | 训练轨迹选择（已包含） |
| `selected_repl_64.json` | heldout repl64 轨迹选择（已包含） |
| `run_train_eval.sh` | 训练 8 个 arm + pool/heldout/teacher eval + 分层分析 |
| `SHA256SUMS` | 数据文件校验和（`sha256sum -c SHA256SUMS`） |
| `README_zh.md` | 本文件 |

`positions.npz` 里的 flag：

- `orig_{HH,HL,LH,LL}`：原实验的四象限（未降采样）。
- `bal_rkl_match_{HH,HL,LH,LL}`：RKL 臂用，每个 1,400。
- `bal_fkl_match_{HH,HL,LH,LL}`：FKL 臂用，每个 1,400。
- `bal_joint3_{...}`：联合 3×3 匹配，每个 1,006（paired 备选）。
- `bal_joint4_{...}`：联合 4×4 匹配，每个 760（paired 备选）。

arm 映射见 `config.json`：

| arm | flag | loss | 象限 |
|---|---|---|---|
| HH-RKL | `bal_rkl_match_HH` | rkl | HH |
| HH-FKL | `bal_fkl_match_HH` | fkl | HH |
| HL-RKL | `bal_rkl_match_HL` | rkl | HL |
| HL-FKL | `bal_fkl_match_HL` | fkl | HL |
| LH-RKL | `bal_rkl_match_LH` | rkl | LH |
| LH-FKL | `bal_fkl_match_LH` | fkl | LH |
| LL-RKL | `bal_rkl_match_LL` | rkl | LL |
| LL-FKL | `bal_fkl_match_LL` | fkl | LL |

## 3. 换机器前要准备什么

当前机器无 GPU，**只生成了 mask 和设计统计，没有训练/评估**。换到 GPU 机器后需要：

### 3.1 代码

整个 repo，重点脚本：

- `scripts/analysis/train_fixed_pool_position_mask_loss.py`
- `scripts/analysis/eval_pool_position_kl.py`
- `scripts/analysis/eval_holdout_kl.py`
- `scripts/analysis/eval_holdout_position_kl.py`
- `scripts/analysis/eval_teacher_eval_kl.py`
- `scripts/analysis/eval_teacher_position_kl.py`
- `scripts/analysis/analyze_heldout_stratified.py`（本任务新增）
- `scripts/analysis/make_balanced_quadrant_masks.py`（重新生成 mask 用）

### 3.2 数据

这些文件不在 git 里（`outputs/` 被 ignore），需要从当前机器拷：

```
outputs/multiquery_fixed_20261109/teacher_logp.jsonl                 (40M, 必须从当前机器拷)
tasks/balanced_quadrants_20261128/positions.npz                     (本任务 mask)
tasks/balanced_quadrants_20261128/pool_positions.npz                (pool 特征, 已包含)
tasks/balanced_quadrants_20261128/selected_64.json                  (已包含)
tasks/balanced_quadrants_20261128/selected_repl_64.json             (已包含)
```

`pool_positions.npz` 是 `outputs/shape_arms_20261116/positions.npz` 的副本，已放进任务目录；如果丢了，脚本会回退到 `outputs/shape_arms_20261116/positions.npz`。

教师评测轨迹在 repo 内：

```
scripts/colab/teacher_prefix_20261124/rollouts/teacher/{aime24,aime25,amc23}.jsonl
```

### 3.3 模型

- 学生 base：Qwen3-1.7B（`BASE`）
- 教师：Qwen3-4B-Instruct-2507（`TEACHER`）

脚本通过环境变量接收路径：

```bash
export BASE=/path/to/Qwen3-1.7B
export TEACHER=/path/to/Qwen3-4B-Instruct-2507
export PY=/path/to/python          # 需要 torch + transformers
```

### 3.4 Python 环境

需要：`torch`、`transformers`、`numpy`。GPU 上建议 `flash-attn`（eval 脚本会在 `--device cuda` 时尝试使用）。

## 4. 运行

```bash
cd /path/to/OPSD_OnPolicyDistillation
REPO=$PWD \
PY=/path/to/python \
BASE=/path/to/Qwen3-1.7B \
TEACHER=/path/to/Qwen3-4B-Instruct-2507 \
bash tasks/balanced_quadrants_20261128/run_train_eval.sh
```

脚本会：

1. 检查必需文件 + GPU；
2. 训练 8 个 arm（每个 200 步、lr=3e-6、bs=64、seed=0，已存在则跳过）；
3. 跑 pool per-position KL；
4. 跑 heldout repl64 aggregate + per-position；
5. 可选跑 teacher aggregate / per-position；
6. 跑 `analyze_heldout_stratified.py`。

输出根目录默认 `outputs/bal_quad_20261128/`：

```
outputs/bal_quad_20261128/
  hh_rkl/train/step_0200/
  hh_fkl/train/step_0200/
  ...
  eval/pool_position_kl.npz
  eval/holdout_repl64.json
  eval/holdout_position_kl.npz
  eval/teacher_eval_kl.json            (RUN_TEACHER_EVAL=1)
  eval/teacher_position_kl.npz         (RUN_TEACHER_POSITION=1)
  heldout_stratified/
    SUMMARY_zh.md
    <arm>/REPORT_zh.md
    <arm>/summary.json
  QUEUE_DONE
```

### 只跑某几个 arm

直接改 `run_train_eval.sh` 里的 `ARMS` 数组，或者单独调用训练脚本：

```bash
python -I scripts/analysis/train_fixed_pool_position_mask_loss.py \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --selected outputs/multiquery_fixed_20261109/state_diversity/selected_64.json \
  --positions-npz tasks/balanced_quadrants_20261128/positions.npz \
  --flag bal_rkl_match_HL --loss rkl \
  --model-path "$BASE" --teacher-path "$TEACHER" \
  --steps 200 --lr 3e-6 --batch-size 64 --seed 0 \
  --out-dir outputs/bal_quad_20261128/hl_rkl/train
```

## 5. heldout 分层分析（本次重点）

`eval_holdout_position_kl.py` 现在不只输出整体，还会对每个 arm 按“与训练分布的相似度”分组。运行：

```bash
python -I scripts/analysis/analyze_heldout_stratified.py \
  --heldout-npz outputs/bal_quad_20261128/eval/holdout_position_kl.npz \
  --train-npz tasks/balanced_quadrants_20261128/positions.npz \
  --config tasks/balanced_quadrants_20261128/config.json \
  --out-dir outputs/bal_quad_20261128/heldout_stratified
```

分层维度：

1. **同象限 vs 其他象限**：heldout 位置是否落在该 arm 训练的熵象限（阈值 1）。
2. **到训练象限的熵距离**：`0`, `(0,0.25]`, `(0.25,0.5]`, `(0.5,1]`, `>1`。
3. **loss-KL 百分位**：heldout KL 在该 arm 训练 KL 分布中的百分位；分 `<5`, `5-25`, `25-75`, `75-95`, `>95`。
4. **kNN 距离**：在 `log10(RKL), log10(FKL)` 标准化空间里，heldout 位置到该 arm 1,400 个训练位置的 10 近邻距离；按 Q1（最相似）到 Q5（最不相似）分组。
5. **top1 一致 / 不一致**。
6. **base RKL/FKL 分档**。

每个组都会报：

- `n`
- `base → arm` 均值
- 均值降幅（base 均值 <0.1 时自动改报绝对中位变化，避免小基数放大百分比）
- 逐位置绝对变化中位数 + IQR
- 改善 / 恶化位置占比
- 对总降幅的贡献

**口径注意：** heldout 的 `H_S/H_T` 是 full-vocab 熵，训练 mask 的象限是 top-60 union 熵。两者阈值同为 1，但会有少量位置口径差异；所以这里用“同象限 / 熵距离”做近似，而不是精确复现训练 mask。

**怎么判断“分布相似的位置更容易受影响”：**

看 `SUMMARY_zh.md` 里同一行的：

- `同象限` 是否明显大于 `其他象限`；
- `kNN Q1` 是否明显大于 `kNN Q5`；
- `KL pct 25-75` 是否明显大于 `KL pct 尾`。

如果三个方向都一致，说明训练效果确实集中在训练分布附近；如果差异很小，说明影响更全局，或者 heldout 与训练分布重叠太少。

注意：kNN 距离与 base KL 大小相关，Q5 往往主要是低 KL 背景位置。判断“相似性”效应时，要同时看 KL 百分位和 base RKL/FKL 分档，避免把“KL 大小”误读成“分布相似”。

如果 `RUN_TEACHER_POSITION=1`，teacher 轨迹也可以做同类的 target / 距离分层；现有脚本是 `scripts/analysis/analyze_teacher_position.py`（按目标相似、距离、benchmark 分组）。

## 6. 可选的 paired 设计

如果一定要做“同一位置换 loss”的 paired 比较，用 `bal_joint4_*`：

```bash
# 8 个 arm 都换成 bal_joint4_{HH,HL,LH,LL}
# RKL 和 FKL 使用同一个 flag（同一批位置）
```

- N=760/象限；RKL SMD≈0.14，FKL SMD≈0.24。
- 建议只在 HL/LH 两个 loss 方向最关键的象限做，作为主实验的稳健性检查。
- 分析时把 RKL/FKL/total KL 作为协变量做 ANCOVA。

## 7. 当前状态 / 复现

- Mask 生成于 2026-11-28，seed=42；重新生成：

```bash
python -I scripts/analysis/make_balanced_quadrant_masks.py \
  --out-dir tasks/balanced_quadrants_20261128 \
  --n 1400 --seed 42
```

- `summary.json` 里有每个设计的 SMD、bin edges、每象限配额。
- 当前机器无 GPU，未训练；所有训练/评估/分层分析都应在 GPU 机器上执行。
