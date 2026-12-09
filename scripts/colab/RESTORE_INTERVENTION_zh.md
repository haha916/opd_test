# R(s) 撤回/注入恢复实验（扩大规模版）

## 0. 一句话

在 **teacher-prefix** 和 **训练时轨迹** 两类 prefix 上，先找出 FKL 修复、RKL 没修复的
token 集合 `R(s)`，然后做五条件对照：

| 条件 | 干预 |
|---|---|
| 原始 FKL | 保持 fixedfkl 原始首 token 分布 |
| FKL 撤回恢复 | 把 `R(s)` 的总概率质量调到 fixedrkl 在该集合上的水平（降低） |
| 原始 RKL | 保持 fixedrkl 原始首 token 分布 |
| RKL 注入恢复 | 把 `R(s)` 的总概率质量调到 fixedfkl 在该集合上的水平（升高） |
| 匹配的假干预 | 对一个匹配的非目标 token 集施加相同的**相对**质量变化 |

EOS 概率保持不变，其他内容 token 按比例吸收质量差。假干预集按 log-prob 签名匹配，
并排除 special / stop / R 本身。

## 1. 和上一轮的关系

- 五条件干预本身**原先就有**：`exploration_20261122_v2/panel_analysis_fixed/PANEL.md`
  在 15 个 base_ref 状态上跑过 original / withdraw_R·P·both / inject_R·P·both / sham
  （8 样本）。本实验复用同一套 `run_panel_branches.py --mode intervention` 和
  `analyze_panel.py`，只是扩大状态数、样本数并换了两类 prefix。
- `exploration_20261122/rollouts/fixedfkl`、`fixedrkl` 两臂自然轨迹**原先也有**
  （各 100 题 × 4 条）；本实验直接把它们作为“训练时轨迹”的默认来源，不重新生成。
- 上一轮 `teacher_prefix_20261124`：80 个位置 × 8 样本，只有 forced/natural，
  组级 CI 半宽 3.5–6.5pp，功效不足。
- 本实验做两件事：
  1. **扩大原 forced/natural 规模**：G1–G4 各 100 个位置、每位置 16 forced +
     32 natural（旧值 20 / 8 / 16），写到独立目录，不覆盖旧结果。
  2. **扩大五条件概率干预**：teacher-prefix 约 200+ 状态、两臂训练轨迹 200 状态，
     每条件 16 样本。
- 旧的 `teacher_prefix_20261124` 和 `exploration_20261122_v2/panel_analysis_fixed`
  结果保持不动，可继续引用。

## 2. 两类轨迹来源

### 2.1 Teacher-prefix

`teacher_prefix_20261124/rollouts/teacher`：teacher（Qwen3-4B-Instruct-2507）在
aime24/aime25/amc23 上每题 4 条，共 400 条。

teacher 状态沿用已有的 `candidates_base.jsonl`（覆盖全部 400 条轨迹，不做轨迹级
筛选），按 G1–G4 分层，每组 60 个位置（旧的 20/组 → 3 倍），
`--question-cap-scope group` 保证四个组都能从同一道题取位置，
`--drop-empty-R` 去掉 R(s) 为空、干预必为 no-op 的状态。
`--per-group 60` 来自候选表容量检查（G4 在 `--max-per-traj 4` 下仍有 158 个可用）。

### 2.2 训练时轨迹

**默认复用原实验已有的两条臂自然轨迹**（不需要重新生成）：

```
outputs/exploration_20261122/rollouts/fixedfkl
outputs/exploration_20261122/rollouts/fixedrkl
```

各 100 题 × 4 条（aime24/aime25/amc23），就是原先 `exploration_20261122` 用过的
fixedfkl/fixedrkl 自然轨迹。两条臂都作为 prefix 来源，状态集是二者的并集；
每臂、每题保留 1 个状态（`--per-question-scope tag`），共 100 题 × 2 臂 = 200 个状态
（比旧的 15-state panel 大一个量级）。

可选覆盖：

- `TRAIN_ROLLOUTS=<jsonl 或目录>`：用单一组轨迹（例如落盘的训练 pool 轨迹），
  **读入全部行**，不使用 `selected_64.json`；16 题 × 8 个/题 = 128 个状态。
- 两个原 rollout 目录都不存在时，现场生成 fixed-pool 轨迹（16 题 × 8 条）作为 fallback。

训练轨迹在 `collect_recovery_states.py` 里按固定位置比例
（0.2/0.4/0.6/0.8）选 prefix；`--stop-when-full` 在每题的保留名额满后跳过剩余
prefix，避免扫完整个文件。选择规则不读 `correct`，不做轨迹级预筛选。

默认名额设置保证**每道题都有机会进入状态集**：
两臂模式是 100 题 × 2 个/题 = 200，fallback 是 16 题 × 8 个/题 = 128，
`--max-states` 等于“题数 × 每题名额”，不会因为全局上限提前截断后面的题；
只在单题名额已满时跳过该题剩余的 prefix。

## 3. R(s) 的定义

对每个位置 s，取 teacher / base / fixedfkl / fixedrkl 的全词表分布：

```
R(s) = { v : p_T(v) > 1%,
             p_base(v) < 1%,
             p_FKL(v) >= 1%,
             p_RKL(v) < 1% }
```

即 **FKL 额外修复、RKL 没修复**的 teacher 支持 token。`R(s)` 为空的位置不进入
状态集（干预会是 no-op）。

## 4. 条件实现

`scripts/analysis/intervention_utils.py`：

- withdraw（FKL 臂）：`sum(p_new[R]) = sum(p_RKL[R])`，R 内部按 `p_RKL` 分配；
- inject（RKL 臂）：`sum(p_new[R]) = sum(p_FKL[R])`，R 内部按 `p_FKL` 分配；
- sham：在非目标内容 token 中按 log-prob 最近匹配一个同样大小的集合，
  施加相同的相对质量因子 `sum(p_other[R]) / sum(p_mu[R])`；
- 每个 stop token 概率精确保持，其他内容 token 按比例吸收质量差，最后不整体
  重归一化（总和为 1，误差在 float 精度内）。

监督检查：`validate_interventions.py --strict` 会在 CPU 上验证方向、总和、
EOS 保持、空 R 不变。

## 5. 分析口径

`analyze_panel.py` 已实现，无需新估计量：

- 每个 state 的 `acc_cond` = 该条件下 16 条续写的正确率；
- `U_cond = mean_state(acc_cond − acc_original)`；
- 配对差 `cond vs sham`、`cond vs original`；
- 全部 CI 是 **按题目聚类的 paired bootstrap**（teacher 按 bench+index，
  train 按原两臂轨迹的 100 个 bench+index 题聚类；16 题 fallback 才是 16 簇）；
- 输出每组的 `n / acc / U [95% CI] / pos/neg`。

五条件最终落在两张表里：`mu = fkl`（original / withdraw_R / sham）和
`mu = rkl`（original / inject_R / sham），合并写入
`RESTORE_INTERVENTION.md`。

**不做 CRN**：各条件按自己的首 token 分布独立采样；样本级配对不做。

## 6. 规模与功效（粗算）

单状态两条件正确率差的 SD ≈ `sqrt(2 p(1-p) / S)`；p=0.5、S=16 → 17.7pp。

| 实验 | 位置/状态数 | 每条件样本 | 朴素 SE | 聚类后大致 CI 半宽 | 可检测组级效应 |
|---|---:|---:|---:|---:|---:|
| 旧 forced/natural | 20/组 | 8 | 5.6pp | ±5–6pp | ~15pp |
| 新 forced/natural | 100/组 | 16 | 1.3–2pp | ±2–3pp | ~6–8pp |
| 新干预 teacher | 200 | 16 | 1.25pp | ±2–3pp | ~6–8pp |
| 新干预 train（两臂轨迹） | 200 | 16 | 1.25pp | ±2–3pp（100 簇） | ~6–8pp |
| 新干预 train（16 题 fallback） | 128 | 16 | 1.6pp | ±3–4pp（16 簇） | ~8–10pp |

注意：默认两臂轨迹有 100 个题簇，与 teacher 同量级；只有 16 题的 fallback
是 16 簇，聚类 bootstrap 的 CI 会明显更宽。这是数据本身的限制，不能靠增加
同一题的 state 解决。

## 7. 运行方式（Colab）

每个 stage 一个 cell，均可断点续跑：

```bash
# 0) 训练轨迹（若 TRAIN_ROLLOUTS 已存在则自动跳过）
STAGES="train_rollouts" bash run_restore_intervention.sh

# 1) 两类 states（各一个 session）
STAGES="states_teacher" bash run_restore_intervention.sh
STAGES="states_train"   bash run_restore_intervention.sh

# 2) 四个干预臂（各一个 session；resume 按 state/condition）
STAGES="interventions_teacher_fkl" bash run_restore_intervention.sh
STAGES="interventions_teacher_rkl" bash run_restore_intervention.sh
STAGES="interventions_train_fkl"   bash run_restore_intervention.sh
STAGES="interventions_train_rkl"   bash run_restore_intervention.sh

# 3) 分析
STAGES="analyze" bash run_restore_intervention.sh
```

Pilot：`PILOT=1`（8 样本、teacher 10/组、train 32 states、forced 20/组）。

默认 `STAGES` 还包含扩大后的原 forced/natural（teacher，100/组 × 16 样本）：

```bash
STAGES="forced_teacher_fkl forced_teacher_rkl analyze_forced" \
  bash run_restore_intervention.sh
```

只想先跑新表时，显式设置：

```bash
STAGES="train_rollouts states_teacher states_train \
        interventions_teacher_fkl interventions_teacher_rkl \
        interventions_train_fkl interventions_train_rkl analyze" \
  bash run_restore_intervention.sh
```

关键环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `TEACHER_ROLLOUTS` | `$TEACHER_ROOT/rollouts/teacher` | teacher 参照轨迹 |
| `TRAIN_ROLLOUTS` | 空 | 单组训练轨迹文件/目录；设置后优先于两臂默认 |
| `TRAIN_ROLLOUTS_FKL` / `_RKL` | `exploration_20261122/rollouts/{fixedfkl,fixedrkl}` | 默认两臂自然轨迹 |
| `TRAIN_MODEL` | `$BASE_MODEL` | fallback 生成训练轨迹的模型 |
| `TRAIN_N_SAMPLES` | 8 | fallback 16 题各生成多少条 |
| `FKL_CKPT` / `RKL_CKPT` | `fixedfkl60` / `fixedrkl60` | 两个臂 |
| `SAMPLES` | 16 | 每条件样本数 |
| `TEACHER_PER_GROUP` | 60 | teacher 每组状态数（×4 组，drop-empty-R 后约 200+） |
| `TEACHER_MAX_STATES` | `4×per_group` | teacher 全局选择上限，默认不截断任何组 |
| `TRAIN_STATES` | 200 | train 保留状态数（两臂 100 题 × 2） |
| `TRAIN_MAX_PER_Q` | 0 | 0=自动（两臂每臂 1、单组 8） |
| `PER_GROUP` | 100 | forced/natural 每组位置数 |
| `FORCE_STATES` | 0 | 设为 1 时重算已存在的 states/distributions |

## 8. 局限

1. **单首 token 干预**：只改第一个 token 的分布，后续 7k token 可以“洗掉”；
   结论是首 token 概率质量的直接效应，不是参数级训练效应。
2. **题簇数**：默认两臂自然轨迹有 100 个题簇，CI 与 teacher 相近；
   只有 16 题 × 8 条的 fallback 是 16 簇，CI 明显更宽。
3. **FKL/RKL 是两个不同模型**：`original FKL vs original RKL` 是模型比较，
   不是同一模型的因果对照；因果对照是每个臂内部的 `real vs sham/original`。
4. **sham 匹配**按 log-prob 签名，不是按 token 类别或位置精确配对；它控制的是
   “同等相对质量变化”而非“完全相同的扰动”。
5. **默认训练轨迹是训练后两臂在 eval 题上的自然轨迹**，不是训练每一步访问的
   state；若要严格 on-policy，把训练时落盘的 rollout 通过 `TRAIN_ROLLOUTS` 传入。
6. **teacher prefix 是分布外状态**；teacher 正确轨迹上自然正确率已很高，
   天花板会压低可测效应。
