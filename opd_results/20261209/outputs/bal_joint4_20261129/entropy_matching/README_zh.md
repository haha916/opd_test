# 教师高熵位置上 FKL 臂的熵是否与教师相当

## 问题

在 `H_T > 1` 的教师高熵位置，FKL 训练后的学生熵 `H_S` 是否接近教师熵 `H_T`？分训练轨迹（pool）和 heldout 看。

现有 joint4 eval 文件只存了：

- `hs_base` / `ht_base`：base 学生 / 教师的 full-vocab 熵（heldout、teacher 轨迹）或 top-60 union 熵（pool）；
- 每个臂的 RKL/FKL 标量。

**没有存训练后各臂的 `H_S`**。所以这个问题不能只靠现有 npz 回答，需要一次额外前向：对每个 FKL 臂在 pool 和 heldout 的教师高熵位置上算 full-vocab 熵。

## 现有数据能给的部分结论

教师高熵位置（`H_T>1`）：

| 数据集 | n | 占全部位置 | base `H_S` | `H_T` | base gap |
|---|---:|---:|---:|---:|---:|
| 训练轨迹 pool（top-60 union） | 7,703 | 8.9% | 1.249 | 1.603 | **−0.354** |
| heldout（full-vocab） | 12,332 | 10.1% | 1.298 | 1.660 | **−0.362** |

按象限拆开，教师高熵 = HH + LH，但两半的性质完全不同：

| 数据集 | 象限 | n | base `H_S` | `H_T` | gap |
|---|---|---:|---:|---:|---:|
| pool | HH | 4,672 | 1.726 | 1.721 | +0.006 |
| pool | LH | 3,031 | 0.514 | 1.422 | **−0.908** |
| heldout | HH | 7,751 | 1.767 | 1.779 | −0.012 |
| heldout | LH | 4,581 | 0.503 | 1.458 | **−0.955** |

- **HH：** base 学生熵已经和教师几乎相同；FKL 训练主要不是“把熵拉上去”，而是保持/微调。
- **LH：** base 学生比教师尖得多；这里才是 FKL 是否能把熵拉到教师水平的关键区域。

FKL 臂的训练 mask 与教师高熵位置的重叠：

| FKL 臂 | 训练象限 | mask∩(`H_T>1`) | mask 上 base `H_S` / `H_T` | 最终 FKL loss |
|---|---|---:|---:|---:|
| `hh_fkl` | HH | **760 / 760** | 1.753 / 1.762 | 0.081 |
| `lh_fkl` | LH | **760 / 760** | 0.628 / 1.405 | 0.047 |
| `hl_fkl` | HL | **0 / 760** | — | 0.027 |
| `ll_fkl` | LL | **0 / 760** | — | 0.014 |

- HH-FKL 和 LH-FKL 的 760 个训练点**全部**是教师高熵；HL-FKL / LL-FKL 完全没在教师高熵位置训练过。
- HH-FKL 的训练点 base 熵已经匹配；LH-FKL 的训练点 base 熵差 0.78，FKL loss 0.047 说明训练后分布已明显靠近教师，但**熵是否等于教师仍需实测**。
- HL-FKL / LL-FKL 只能靠迁移，预期匹配程度更弱。

同一批教师高熵位置上，FKL 残差（现有数据）：

| 数据集 | 臂 | FKL base → arm | FKL 残差 |
|---|---|---:|---:|
| pool | hh_fkl | 2.267 → 0.882 | 0.882 |
| pool | lh_fkl | 2.267 → 0.815 | 0.815 |
| pool | hl_fkl | 2.267 → 1.302 | 1.302 |
| pool | ll_fkl | 2.267 → 1.129 | 1.129 |
| heldout | hh_fkl | 2.152 → 1.016 | 1.016 |
| heldout | lh_fkl | 2.152 → 0.947 | 0.947 |
| heldout | hl_fkl | 2.152 → 1.297 | 1.297 |
| heldout | ll_fkl | 2.152 → 1.123 | 1.123 |

HH/LH 臂的 FKL 残差更低（~0.8–1.0），HL/LL 臂更高（~1.1–1.3）；但 FKL 残差不为 0，不能直接推出熵相等。

## 需要跑什么

脚本：`scripts/analysis/eval_entropy_at_positions.py`

对 pool 和 heldout 各跑一次，模型包含 base + 4 个 FKL 臂（可选加 RKL 臂作对照）：

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B

# 训练轨迹 pool
$PY -I scripts/analysis/eval_entropy_at_positions.py \
  --positions-npz tasks/balanced_quadrants_20261128/positions.npz \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --selected tasks/balanced_quadrants_20261128/selected_64.json \
  --models base=$BASE \
           hh_fkl=outputs/bal_joint4_20261129/hh_fkl/train/step_0200 \
           hl_fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
           lh_fkl=outputs/bal_joint4_20261129/lh_fkl/train/step_0200 \
           ll_fkl=outputs/bal_joint4_20261129/ll_fkl/train/step_0200 \
  --teacher-path $TEACHER --device cuda \
  --teacher-high-threshold 1.0 \
  --out outputs/bal_joint4_20261129/entropy_matching/pool_entropy.npz

# heldout repl64
$PY -I scripts/analysis/eval_entropy_at_positions.py \
  --positions-npz outputs/bal_joint4_20261129/eval/holdout_position_kl.npz \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --selected outputs/multiquery_fixed_20261109/state_diversity/selected_repl_64.json \
  --models base=$BASE \
           hh_fkl=outputs/bal_joint4_20261129/hh_fkl/train/step_0200 \
           hl_fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
           lh_fkl=outputs/bal_joint4_20261129/lh_fkl/train/step_0200 \
           ll_fkl=outputs/bal_joint4_20261129/ll_fkl/train/step_0200 \
  --teacher-path $TEACHER --device cuda \
  --teacher-high-threshold 1.0 \
  --out outputs/bal_joint4_20261129/entropy_matching/heldout_entropy.npz
```

- 脚本先算 teacher 的全词表熵 `ht`，只在 `ht > 1` 的位置算学生熵；其他位置 `hs_<model>` 为 NaN。
- 想算所有位置加 `--compute-all`。
- 输出：`traj/pos/ht/keep/hs_<model>`，旁边写 `.summary.json`。
- 当前这台机器只有 1 个 CPU 核、无 GPU、cgroup 2GB，无法加载模型；dry-run（位置对齐检查）可以跑。正式运行需要 GPU/大内存机器。

## 建议的分析口径

1. 对每个 FKL 臂、每个数据集：
   - 在 `keep` 位置上报 `H_S(arm)`、`H_T`、gap `H_S−H_T`、ratio `H_S/H_T`；
   - 报 `base gap` 与 `arm gap` 的变化（FKL 训练是否把 gap 拉向 0）；
   - 报 `|gap|≤0.1 / ≤0.25 / ≤0.5` 的位置比例，以及 `H_S/H_T ∈ [0.9,1.1]` 的比例。
2. 分开看：
   - **pool 训练 mask**（该臂自己的 760 个点；只有 HH-FKL / LH-FKL 有教师高熵点）；
   - **pool 非训练教师高熵位置**（迁移）；
   - **heldout 教师高熵位置**（独立泛化）。
3. 再按 HH vs LH 拆分（HH base 已匹配，LH base 尖得多），避免把两种机制混在一起。
4. 可选：把 RKL 臂也放进同一张表，检验“FKL 更贴近教师熵”是否成立。

## 预期

- HH-FKL：训练点 base 已匹配，FKL 训练后大概率仍接近 `H_T`；但仍需实测（FKL 可能在 teacher 尾部覆盖上改变熵）。
- LH-FKL：训练点 base 差 0.78，FKL loss 0.047 说明分布靠近教师；**这是最值得看的一组**——若 `H_S` 升到接近 1.4，说明 FKL 能修复“学生过尖”；若仍远低于教师，说明 FKL 只在 teacher 支持的高概率 token 上对齐，没有恢复尾部熵。
- HL-FKL / LL-FKL：没有在教师高熵位置训练，FKL 残差也更高（~1.1–1.3），预期熵匹配更弱。
- pool vs heldout：如果两者结论一致，说明是 FKL 的稳定性质；如果 heldout 明显更差，则更多是训练位置的特异性。
