# joint4 跨象限 KL/prompt 匹配对照 mask

## 目的

joint4 的 HL 训练位置是在 **HL 熵象限**内选的 760 个点。为了区分：

- “HL 熵象限本身有额外价值”，还是
- “只要初始 RKL/FKL 和 prompt 构成相同，非 HL 位置也能带来同样收益”，

这里构造一个 **cross-quadrant control**：

- 从高 KL 池（`RKL1>0.2` 且四个熵象限之一）中选 760 个点；
- **排除 HL 象限**（默认），即控制臂完全不使用 HL 位置；
- 与 `bal_joint4_HL` 的 760 个目标位置做 **同一 prompt 内 1:1 最近邻匹配**，匹配空间为标准化后的 `(log10 RKL, log10 FKL)`；
- prompt 位置数与目标 mask **完全一致**；
- 与目标 mask **零重叠**。

这样控制臂在初始 RKL/FKL 分布和 prompt 构成上尽量贴近 HL 臂，但熵象限来源不同（HH/LH/LL）。下一轮在同一个 760 点 flag 上训练 RKL/FKL 各一个臂，就能直接比较“按熵选点”相对“单纯按 KL 选点”的增益。

## 匹配结果

目标：`bal_joint4_HL`，760 个位置，61 条轨迹，16 个 prompt。

候选：`RKL1>0.2` 且至少一个 teacher/student 熵 >1，排除目标 760 个位置，排除 HL 象限 → **16,771** 个候选。

控制 mask：760 个唯一位置，与目标重叠 **0**。

### 象限构成

| 象限 | 控制 mask | 目标 mask |
|---|---:|---:|
| HH | 270 | 0 |
| HL | 0 | 760 |
| LH | 74 | 0 |
| LL | 416 | 0 |

### RKL / FKL 分布匹配

| 统计量 | RKL 目标 | RKL 控制 | FKL 目标 | FKL 控制 |
|---|---:|---:|---:|---:|
| mean | 2.559 | 2.536 | 2.104 | 2.102 |
| std | 2.560 | 2.471 | 2.156 | 2.180 |
| p10 | 0.414 | 0.413 | 0.286 | 0.292 |
| median | 1.628 | 1.615 | 1.278 | 1.289 |
| p90 | 5.758 | 5.989 | 4.709 | 4.733 |

- SMD：RKL **−0.0091**，FKL **−0.0011**（均值和目标几乎相同）。
- std ratio：RKL **0.965**，FKL **1.011**。
- 匹配距离（标准化 2D 空间）：median **0.043**，p90 **0.108**，max **0.555**。

### 4×4 联合分档

用目标 mask 的 RKL/FKL 分位边界，target 与 control 的 4×4 单元计数：

```
target:
[[152,  38,   0,   0],
 [ 38, 114,  36,   2],
 [  0,  35,  89,  66],
 [  0,   3,  65, 122]]

control:
[[153,  41,   0,   0],
 [ 32, 116,  35,   3],
 [  1,  34,  88,  64],
 [  0,   0,  65, 126]]
```

总绝对差 **26 / 760 = 3.4%**，单格最大差 **6**。联合分布也基本对齐。

### prompt 构成

16 个 prompt 的目标/控制位置数完全一致（见 `summary.json` 的 `prompt_counts`）。

## 文件

| 文件 | 说明 |
|---|---|
| `positions_control.npz` | 86,803 行的 pool 位置；包含 `ctrl_klmatch_HL` bool flag，以及 `bal_joint4_HL` 参考 flag、`traj/pos/hs/ht/rkl1/rkl/fkl` |
| `summary.json` | 完整匹配统计、候选定义、象限构成、4×4 单元计数、prompt counts |
| `selected_positions.csv` | 选中的 760 个位置（traj,pos,prompt,quadrant,rkl,fkl,hs,ht） |
| `config_control.json` | 下一轮两个控制臂的配置骨架（`CTRL-RKL`、`CTRL-FKL`） |

## 下一轮怎么用

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507
CTRL_POS=outputs/bal_joint4_20261129/control_masks/positions_control.npz

# 控制臂：RKL
$PY -I scripts/analysis/train_fixed_pool_position_mask_loss.py \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --selected tasks/balanced_quadrants_20261128/selected_64.json \
  --positions-npz "$CTRL_POS" --flag ctrl_klmatch_HL --loss rkl \
  --model-path "$BASE" --teacher-path "$TEACHER" \
  --steps 200 --lr 3e-6 --batch-size 64 --seed 0 \
  --out-dir outputs/bal_joint4_20261129/ctrl_rkl/train

# 控制臂：FKL（如果本轮只做 RKL，可跳过）
$PY -I scripts/analysis/train_fixed_pool_position_mask_loss.py \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --selected tasks/balanced_quadrants_20261128/selected_64.json \
  --positions-npz "$CTRL_POS" --flag ctrl_klmatch_HL --loss fkl \
  --model-path "$BASE" --teacher-path "$TEACHER" \
  --steps 200 --lr 3e-6 --batch-size 64 --seed 0 \
  --out-dir outputs/bal_joint4_20261129/ctrl_fkl/train
```

训练后按 joint4 的同一套 eval 流程跑 pool / heldout / teacher，然后与 `hl_rkl` / `hl_fkl` 比较。注意控制臂的 `test` 位置不是 HL，所以分析时要按“同一批 760 个控制位置”和“同一批 760 个 HL 位置”分开报告。

## 注意

- **不是随机对照**：这是与 HL 目标 1:1 匹配的代理对照；它保持 KL/prompt 构成，但位置之间的相关性可能不同。
- **默认不含 HL**：这是为了最大化“熵选择 vs KL 选择”的对比。如果希望允许少量 HL 位置，可用 `--allow-target-quadrant` 重新生成；之前测试的版本会包含 34 个 HL 位置，匹配质量几乎不变。
- **联合分布不是精确配额**：4×4 单元总差 3.4%，单格最大 6；如果下一轮需要更严格的单元配额，可以在此脚本基础上加一个整数规划/最小费用流分配。
- **LL 占比高**：控制 mask 中 LL 占 416/760（54.7%）。这是因为 HL 目标的高 RKL/FKL 尾部在 LL 中也有足够候选；分析时要留意 loss 方向与象限构成的交互。
- 生成脚本：`scripts/analysis/build_cross_quadrant_control_mask.py`。
