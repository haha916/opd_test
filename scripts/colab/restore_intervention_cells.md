# R(s) 撤回/注入恢复实验：Colab 执行单

适用：Colab 新 runtime，按 Cell 0 → 1 → 2 → 3 → 4a/4b/4c/4d → 5 顺序执行。
一个 stage 一个 cell；每个生成 stage 都可断点续跑。

代码版本：`haha916/opd_test` main（含 `run_restore_intervention.sh`）。

---

## Cell 0 — mount Drive + 环境自检

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%%bash
set -uo pipefail
REPO=/content/OPSD_OnPolicyDistillation
PY=/content/verl_env/bin/python
OUT=/content/drive/MyDrive/outputs
[ -x "$PY" ] && echo "OK python" || echo "MISS python"
for f in \
  "$OUT/teacher_prefix_20261124/rollouts/teacher" \
  "$OUT/teacher_prefix_20261124/familiarity.jsonl" \
  "$OUT/fixedfkl60/train/step_0060/config.json" \
  "$OUT/fixedrkl60/train/step_0060/config.json" \
  /content/models/Qwen3-1.7B/config.json \
  /content/models/Qwen3-4B-Instruct-2507/config.json; do
  [ -e "$f" ] && echo "OK   $f" || echo "MISS $f"
done
"$PY" -c "import torch, transformers, vllm; print('env OK')"
```

---

## Cell 1 — 训练时轨迹（二选一）

**A. 默认：复用原实验已有的 fixedfkl / fixedrkl 自然轨迹**

```bash
%%bash
set -uo pipefail
export STAGES="train_rollouts"   # 两个目录都存在则自动跳过生成
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

默认路径：

```
$OUTPUT_ROOT/exploration_20261122/rollouts/fixedfkl
$OUTPUT_ROOT/exploration_20261122/rollouts/fixedrkl
```

各 100 题 × 4 条（aime24/aime25/amc23），正是原先实验用过的两条臂自然轨迹；
读入全部题，不用 `selected_64.json`。

**B. 用自己的训练轨迹文件**（读入全部行；**单一组**轨迹，不能把两个臂的目录
一起塞进 `TRAIN_ROLLOUTS`，否则 `(bench, index, sample)` 会冲突）：

```bash
%%bash
set -uo pipefail
export TRAIN_ROLLOUTS=/content/drive/MyDrive/outputs/your_train_rollouts.jsonl
export STAGES="train_rollouts"
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

**C. 现场生成 fallback**（两个原 rollout 目录都不存在时，16 题 × 8 条）：

```bash
%%bash
set -uo pipefail
export TRAIN_PROMPTS=/content/drive/MyDrive/outputs/teacher_state_traj_20261109/prompts.pkl
export TRAIN_QUERIES=/content/drive/MyDrive/outputs/diverse_queries_20261109.json
export TRAIN_PARQUET=/content/data/grpo_processed/train_opd_5120.parquet
export TRAIN_N_SAMPLES=8
export STAGES="train_rollouts"
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

生成结果在 `$OUT_ROOT/train_rollouts/train.jsonl`，后续 stage 会自动使用。
若 `TRAIN_PROMPTS` / `TRAIN_QUERIES` 不存在，先确认它们在 Drive 的实际路径。

---

## Cell 2 — teacher-prefix states

```bash
%%bash
set -uo pipefail
export STAGES="states_teacher"
export TEACHER_PER_GROUP=60        # 4 组 × 60 = 240 个候选；drop-empty-R 后约 200+
export TEACHER_MAX_PER_Q=2
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

选择用的是已有的 teacher candidate 表（覆盖全部 400 条 teacher 轨迹，不筛轨迹），
按 G1–G4 分层；`--drop-empty-R` 去掉 R(s) 为空、干预必为 no-op 的状态。
输出：`outputs/restore_intervention_20261126/states_teacher/{states.jsonl,distributions.npz}`

---

## Cell 3 — training-time states

```bash
%%bash
set -uo pipefail
export STAGES="states_train"
export TRAIN_STATES=200            # 100 题 × 每条臂 1 个状态 = 200
export TRAIN_MAX_PER_Q=1           # 每臂、每题 1 个（scope=tag）
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

两臂模式会自动用 `--per-question-scope tag`，fkl/rkl 各占一半状态。
若用 `TRAIN_ROLLOUTS` 的单组 16 题 fallback，runbook 自动切回
`scope=global`、每题 8 个、共 128 个状态（`TRAIN_MAX_PER_Q=0` 时自动判断）。

输出：`outputs/restore_intervention_20261126/states_train/{states.jsonl,distributions.npz}`

---

## Cell 4a — FKL 臂：original / withdraw_R / sham

```bash
%%bash
set -uo pipefail
export STAGES="interventions_teacher_fkl"
export SAMPLES=16
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

## Cell 4b — RKL 臂：original / inject_R / sham

```bash
%%bash
set -uo pipefail
export STAGES="interventions_teacher_rkl"
export SAMPLES=16
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

## Cell 4c — training 轨迹上的 FKL 臂

```bash
%%bash
set -uo pipefail
export STAGES="interventions_train_fkl"
export SAMPLES=16
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

## Cell 4d — training 轨迹上的 RKL 臂

```bash
%%bash
set -uo pipefail
export STAGES="interventions_train_rkl"
export SAMPLES=16
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

---

## Cell 5 — 五条件表

```bash
%%bash
set -uo pipefail
export STAGES="analyze"
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

输出：

- `outputs/restore_intervention_20261126/RESTORE_INTERVENTION.md`
- `.../analysis/teacher/PANEL.md`、`.../analysis/train/PANEL.md`
- `.../analysis/{teacher,train}/intervention_utility.json`

表里每个 `mu` 一张：

| condition | n | acc | U vs original [95% CI] | pos/neg |
|---|---:|---:|---:|---:|

`mu=fkl` 给出 原始 FKL / FKL 撤回恢复 / 匹配假干预；
`mu=rkl` 给出 原始 RKL / RKL 注入恢复 / 匹配假干预。
`withdraw_R_vs_sham` / `inject_R_vs_sham` 是扣除假干预后的效应。

---

## Cell 6（可选）— 扩大原 forced/natural

G1–G4 各 100 个位置，每位置 16 forced + 32 natural（旧值 20 / 8 / 16）：

```bash
%%bash
set -uo pipefail
export PER_GROUP=100
export SAMPLES=16
export STAGES="forced_teacher_fkl forced_teacher_rkl analyze_forced"
bash /content/OPSD_OnPolicyDistillation/scripts/colab/run_restore_intervention.sh
```

输出：`outputs/restore_intervention_20261126/forced_teacher/{fkl,rkl}/` 与
`analysis_forced_teacher/TEACHER_PREFIX_CF.md`。

---

## 常用覆盖

| 变量 | 作用 |
|---|---|
| `OUT_ROOT` | 本实验输出根目录（默认 `outputs/restore_intervention_20261126`） |
| `TRAIN_ROLLOUTS` | 训练轨迹文件/目录；设置后跳过生成 |
| `TEACHER_PER_GROUP` / `TRAIN_STATES` | 两类状态的保留数 |
| `SAMPLES` | 每条件样本数；16 是正式值，8 可用于 pilot |
| `PILOT=1` | 一键 pilot（8 样本、10/组、32 train、forced 20/组） |
| `FORCE_STATES=1` | 改了 scale 参数后强制重算已存在的 states |
| `FKL_CKPT` / `RKL_CKPT` | 覆盖两个臂的 checkpoint |

## 说明

- 状态选择不读正确率、不预筛轨迹：按 response 固定比例取 prefix，
  每题保留名额满后跳过剩余 prefix（`--stop-when-full`）。
- 默认 train 用原两臂轨迹，覆盖 100 题（100 个聚类簇），与 teacher 同量级；
  只有 16 题 fallback 时聚类 CI 会更宽。
- 干预只改首 token 分布；EOS 质量保持不变；假干预施加相同的相对质量变化。
