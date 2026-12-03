# 轨迹刷新三分支实验：Colab 执行单

设计：从同一个中期 checkpoint（模型 + AdamW 优化器状态）分叉，三条分支在
相同训练题目、loss（默认全位置 RKL；`LOSS=fkl` 换成 FKL）、token 归一化和
训练 token 预算下各训一小段：

| 分支 | 这一段用什么轨迹 | 回答的问题 |
|---|---|---|
| A | 继续复用原来冻结的 base 轨迹（`selected_64`） | 同一批教师信号还有多少可学？ |
| B | 用 base 在同一批题上重新采样一次，再冻结 | 单纯增加轨迹多样性能带来多少？ |
| C | 用当前学生（分支点 checkpoint）在同一批题上重新采样，再冻结 | 贴近当前策略额外值多少？ |

测量：分支前用分支点学生在**留出题**上生成一小批 rollout 并冻结，缓存教师
top-K；A/B/C 每训练相同数量 token，就在这批前缀上测一次师生 KL（RKL/FKL）。
同时测原训练前缀上的 KL，以及留出题自由生成正确率。

---

## 前提：数据和代码

**代码和数据都在 git 里**，在 `haha916/opd_test` main 的
`assets/branch_refresh_20261201/`：

```
assets/branch_refresh_20261201/train_64.jsonl              # 现有 64 条训练轨迹
assets/branch_refresh_20261201/selected_64.json
assets/branch_refresh_20261201/prompts.pkl                 # 128 题的留出题池
assets/branch_refresh_20261201/diverse_queries_20261109.json
assets/branch_refresh_20261201/train_opd_5120.parquet      # ground truth
```

**不需要上传任何数据到 Drive。** `run_branch_refresh.sh` 默认直接读这些
assets。

Cell 1 在**新 runtime** 上要做的是：

- clone/pull repo（拿到代码 + assets）
- 建 `/content/verl_env`（vLLM/verl，已有则跳过）
- 下载 `Qwen3-1.7B` 和 `Qwen3-4B-Instruct-2507`
- 安装 B/C 池选择需要的 `scikit-learn`

结果默认同步到 Drive 的 `outputs/branch_refresh_20261201/`（只是保存结果，
与输入数据无关）；不想用 Drive 就设 `OUT_ROOT=/content/branch_refresh_out`。

- GPU 需要 ≥24 GB 显存（teacher 4B + student 1.7B + AdamW 状态 ≈18 GB，
  另加激活）；A100 40 GB 最稳。运行时**不要中途重启**：trunk 的
  `optimizer.pt` 约 7 GB，默认放在 Colab 本地 `/content`，重启会丢。
  如果必须跨 session，把 `WORK_ROOT` 指到 Drive（写入约 7 GB，较慢）。

---

## Cell 0 — mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

## Cell 1 — fresh runtime setup + 代码/模型/数据检查

新 runtime 的 `/content` 是空的；这一格按其他 Colab runbook 的同一套流程
clone/pull repo、建 `/content/verl_env`、下载 Qwen3-1.7B 和
Qwen3-4B-Instruct-2507、安装 scikit-learn，最后检查 git 里的实验 assets。
已有环境会自动跳过。

```bash
%%bash
set -euo pipefail
REPO=/content/OPSD_OnPolicyDistillation
VENV=/content/verl_env
MODELS=/content/models
ASSETS=$REPO/assets/branch_refresh_20261201

# 1) repo（代码 + assets 都从 git 来）
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" pull --ff-only || true
else
  git clone --depth 1 --branch main https://github.com/haha916/opd_test.git "$REPO"
fi
git -C "$REPO" log --oneline -1

# 2) venv + vLLM/verl（不下载模型/数据、不训练）
if [ ! -x "$VENV/bin/python" ]; then
  REPO_DIR="$REPO" VENV_DIR="$VENV" MODEL_ROOT="$MODELS" DATA_DIR=/content/data \
  INSTALL_ENV=1 DOWNLOAD_MODELS=0 PREPARE_DATA=0 RUN_PIPELINE=0 \
    bash "$REPO/scripts/colab/bootstrap_colab.sh"
fi

# 3) student Qwen3-1.7B + teacher Qwen3-4B-Instruct-2507
if [ ! -f "$MODELS/Qwen3-1.7B/config.json" ] \
   || [ ! -f "$MODELS/Qwen3-4B-Instruct-2507/config.json" ]; then
  PYTHON="$VENV/bin/python" MODEL_ROOT="$MODELS" \
  STUDENT_ID=Qwen/Qwen3-1.7B \
  TEACHER_ID=Qwen/Qwen3-4B-Instruct-2507 \
    bash "$REPO/scripts/utils/download_qwen3_models.sh"
fi

# 4) B/C 池的 state-diversity 选择需要 sklearn
"$VENV/bin/python" -m pip install -q scikit-learn

# 5) 自检：环境 + 代码 + 模型 + git assets
echo
echo "=== setup check ==="
missing=0
for f in \
  "$VENV/bin/python" \
  "$MODELS/Qwen3-1.7B/config.json" \
  "$MODELS/Qwen3-4B-Instruct-2507/config.json" \
  "$REPO/scripts/colab/run_branch_refresh.sh" \
  "$REPO/scripts/analysis/train_fixed_pool_branch_rkl.py" \
  "$ASSETS/train_64.jsonl" \
  "$ASSETS/selected_64.json" \
  "$ASSETS/prompts.pkl" \
  "$ASSETS/diverse_queries_20261109.json" \
  "$ASSETS/train_opd_5120.parquet"; do
  if [ -e "$f" ]; then
    echo "OK   $f"
  else
    echo "MISS $f"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo
  echo "assets 缺失说明 git pull/clone 没拿到最新 main；先检查 git log。"
  exit 1
fi

"$VENV/bin/python" -c "import numpy, torch, transformers, vllm, sklearn; print('env OK')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

如果 `MISS` 的是 `assets/branch_refresh_20261201/*`，说明 repo 不是最新的
`haha916/opd_test` main；不要上传数据，直接：

```bash
git -C /content/OPSD_OnPolicyDistillation pull --ff-only
git -C /content/OPSD_OnPolicyDistillation log --oneline -1
```

---

## Cell 2 — 准备：留出题 + 原训练前缀教师缓存

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="prep"
bash scripts/colab/run_branch_refresh.sh
```

产物（`WORK_ROOT` 默认 `/content/branch_refresh_work`）：

- `heldout/heldout_queries.json`：32 道留出题（16 个簇 × 2，排除训练代表）
- `prefixes/train_prefix.jsonl` + `train_prefix_teacher_top128.npz`：
  原 64 条训练轨迹的冻结前缀与教师 top-128

---

## Cell 3 — 训练 trunk 到中期 checkpoint（默认 step 100）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="trunk"
export TRUNK_TARGET_STEP=100
bash scripts/colab/run_branch_refresh.sh
```

产物：`WORK_ROOT/trunk/step_0100/`（HF 权重 + tokenizer +
`optimizer.pt` + `trainer_state.json` + `rng_state.pt`）。

trunk 用原 base 轨迹、全位置 RKL、lr 3e-6、bs 64、seed 0。它不是被比较的
分支，只是提供“同一个中期 checkpoint + 优化器状态”的分叉点；A 分支会从
它继续同一批数据。

---

## Cell 4 — 分支 B 的数据：base 重新采样

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="pool_base"
bash scripts/colab/run_branch_refresh.sh
```

16 题 × 64 条新 rollout（与原始池同协议），按同一 state-diversity 流程选
64 条，写到 `WORK_ROOT/pools/base_resampled/`。

---

## Cell 5 — 分支 C 的数据：分支点学生重新采样

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="pool_student"
export BRANCH_STEP=100
bash scripts/colab/run_branch_refresh.sh
```

从 `trunk/step_0100` 生成 16 题 × 64 条，按同一流程选 64 条。

---

## Cell 6 — 分支点留出前缀 + 教师缓存

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="heldout_prefix"
export BRANCH_STEP=100
export HELDOUT_PER_CLUSTER=2     # 32 道留出题
export HELDOUT_SAMPLES=8         # 每题 8 条，共 256 条
bash scripts/colab/run_branch_refresh.sh
```

产物：

- `heldout/step_0100_rollouts.jsonl`
- `prefixes/student_step0100.jsonl` + `student_step0100_teacher_top128.npz`
- `accuracy/branchpoint.json`（分支点的留出题正确率）

---

## Cell 7a / 7b / 7c — 三条分支

三条分支都从 `trunk/step_0100` 加载同一模型 + 优化器状态；RKL、token-mean
归一化、训练 token 预算相同。默认预算是 A 池 50 个完整 pass：

```
50 × 86,803 ≈ 4,340,150 tokens
```

A：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="branch_A"
bash scripts/colab/run_branch_refresh.sh
```

B：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="branch_B"
bash scripts/colab/run_branch_refresh.sh
```

C：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="branch_C"
bash scripts/colab/run_branch_refresh.sh
```

每条分支在 0/20/40/60/80/100% token 预算处自动评估两组冻结前缀
（`train` 与 `student`），写
`runs/step0100/branches/{A,B,C}/eval_metrics.jsonl` 和逐位置 `eval/*.npz`。

---

## Cell 8 — 终点自由生成正确率

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="accuracy"
bash scripts/colab/run_branch_refresh.sh
```

每条分支终点在同样的 32 道留出题上生成 8 条，用项目 boxed-answer checker
打分，写 `runs/step0100/accuracy/{A,B,C}_final.json`。

---

## Cell 9 — 汇总

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

产物（默认 `BRANCH_STEP=100`，所以运行目录是 `work/runs/step0100/`）：

- `$WORK_ROOT/runs/step0100/results/REPORT_zh.md`
- `$WORK_ROOT/runs/step0100/results/analysis.json`
- 小结果同步到 `MyDrive/outputs/branch_refresh_20261201/results/step0100/`

表里每个分支给出：

- 训练步数 / 已训练 token / 终点
- `train` 与 `student` 前缀上的 KL 曲线（tokens → mean RKL 和 mean FKL）
- 终点 A−B / A−C / B−C 的配对差（question-clustered bootstrap 95% CI）
- 留出题 sample acc / question acc / pass@k / maj@k

---

## Cell 10（可选）— 早/晚 checkpoint 重复

trunk 支持继续往后训并再存一个分叉点：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export STAGES="trunk"
export TRUNK_TARGET_STEP=150        # 从 step_0100 继续 50 步
bash scripts/colab/run_branch_refresh.sh
```

然后设置 `BRANCH_STEP=150` 重跑 `pool_student`、`heldout_prefix`、
`branch_A/B/C`、`accuracy`、`analyze`（结果目录会自动带 `step0150` 后缀）。
早 checkpoint（如 50）需要重新从 base 训到 50，或在此前的 trunk 运行中
用 `TRUNK_TARGET_STEP=50` 先跑一轮。

**注意**：每个分叉点都需要该 checkpoint 的 `optimizer.pt`（约 7 GB）。
只保留当前轮需要的那一份，其余可删，避免 Drive/本地磁盘吃紧。

---

## Cell 11 — 用 FKL 重跑三条分支（同一 trunk/pool，控制变量）

只把**分支**的训练 loss 从 RKL 换成 FKL；trunk 仍用 `TRUNK_LOSS=rkl`，
B/C 的轨迹池和 `student` 评估前缀都复用上一轮。这样和 RKL 结果的唯一区别
就是分支目标函数。FKL 是 mass-covering 方向，主要看 FKL 曲线；RKL 作为
覆盖/尖锐度的诊断。

如果上一轮 Colab runtime 还活着、`/content/branch_refresh_work/trunk/step_0100/optimizer.pt`
还在，只跑分支 + 正确率 + 汇总：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export LOSS=fkl
export RUN_SUFFIX=_fkl
export STAGES="heldout_prefix branch_A branch_B branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

如果换到了新 runtime、上一轮的 trunk/pool 已经没了，先把 trunk 和池子重建
（这些 stage 与 RKL 轮完全相同；`trunk` 的 loss 保持 `TRUNK_LOSS=rkl`）：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export LOSS=fkl
export RUN_SUFFIX=_fkl
export STAGES="prep trunk pool_base pool_student heldout_prefix branch_A branch_B branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

产物在 `/content/branch_refresh_work/runs/step0100_fkl/`，小结果同步到
`MyDrive/outputs/branch_refresh_20261201/results/step0100_fkl/`。报告会同时
给出 RKL/FKL 曲线和两组终点表，并标注 `训练 loss = FKL`。

可选：混合方向用 `LOSS=rkl_fkl FKL_WEIGHT=1.0 RUN_SUFFIX=_rklfkl`，其余同上。
不建议为了这一轮改 `TRUNK_LOSS=fkl`：那会改变分叉点，也会让 C 池需要重采，
失去与 RKL 轮的受控对比。

---

## Cell 12 — 重新生成 B，重做 B（RKL，B2）

这一轮新增 `pool_base2`：base Qwen3-1.7B 在同一 16 题上再独立采一轮
（默认 16×64，`POOL2_SEED=1`），仍用教师最后一层隐状态的 8 个位置做
PCA+KMeans 覆盖筛选，选 64 条。B2 就是这批新轨迹训练的分支，用来检验
上一轮 B 的结果是不是 B 抽样波动。

如果只想看 A/B2/C，用 `BRANCHES="A B2 C"`；想在同一份报告里直接比较旧 B
和新 B2，就用 4 分支 A/B/B2/C。

### 老 runtime（trunk/pools/prefixes 都在）

直接把 B2 加进旧 run root，复用旧 A/B/C 和同一批冻结前缀：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
git pull --ff-only
export LOSS=rkl
export RUN_SUFFIX=
export BRANCHES="A B B2 C"
export STAGES="pool_base2 branch_B2 accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

这会在 `runs/step0100/` 里加 `branches/B2`，并把报告写成 A/B/B2/C。
旧 A/B/C 的 eval npz 和 B2 用的是同一批 `prefixes/student_step0100.jsonl`，
配对分析有效。旧报告会被覆盖；想保留一份就设 `RUN_SUFFIX=_b2` 并加上
`restore_run`（旧 runtime 的 prefixes/cache 还在，恢复是有效的）。

### 新 runtime（必须先有同一 trunk/prefixes）

**不要**在新 runtime 上把旧 eval npz 和新 trunk 重采的 `student_step0100`
混用：`restore_run` 只恢复分支小结果，恢复不了旧 trunk 的
`prefixes/student_step0100.jsonl` 和教师 cache；旧 eval npz 是按旧前缀算的，
换成新前缀后配对分析会失效。

正确做法：先跑完 Cell 11 的 full pipeline（生成新 trunk、旧 B/C 池、
留出前缀和 FKL 分支），然后在**同一个 trunk/prefixes** 上把 RKL 的
A/B/B2/C 都重训一遍：

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export LOSS=rkl
export RUN_SUFFIX=_rkl_b2
export BRANCHES="A B B2 C"
export STAGES="pool_base2 branch_A branch_B branch_B2 branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

这样 FKL A/B/C（Cell 11）和 RKL A/B/B2/C（这一格）来自同一个新 trunk 和
同一批冻结前缀，B2−B、B2−C 以及 RKL/FKL 对比都是有效的。代价是 A/C 的
RKL 分支也要重训（约多 50 分钟），但这是新 runtime 上唯一干净的比较方式。

产物：

- 老 runtime：`runs/step0100/`，同步到 `results/step0100/`（A/B/B2/C）。
- 新 runtime：`runs/step0100_rkl_b2/`，同步到 `results/step0100_rkl_b2/`
  （A/B/B2/C）；FKL 在 `results/step0100_fkl/`。

报告里出现 B2 时会自动加一行说明；B2−B 反映 B 的抽样波动，B2−C 用于判断
on-policy 优势是否稳健。

如果下一轮要做长度匹配的 B/C 对照，建议这次就把 B2 池采大一点：
`POOL2_SAMPLES=128`（16×128=2048 条候选），这样下一轮有更多长轨迹可选；
默认 64 与上一轮 B 完全同协议，适合做纯复现。

---

## Cell 13 — 60 步分叉点 + 90 pass 分支预算（RKL + FKL 两臂）

把分叉点从 step 100 提前到 step 60，分支 token 预算从 50 pass 加到 90 pass
（90 × 86,803 = **7,812,270 token**）。60 步 trunk + 90 pass 分支合计
13,020,450 token，与 100 步 + 50 pass 那轮的总训练 token 相同。两臂共用
同一个 `step_0060` trunk、同一批 A/B/B2 池（老 runtime 已有则复用）和同一套
`student_step0060` 留出前缀，只有分支 loss 不同。

> 从全新 runtime 开始的完整全流程版本（环境/模型/数据/trunk/两臂）见
> `scripts/colab/branch_refresh_20261203_cells.md`。

### 13a — 共用准备（RKL/FKL 两臂都先跑这一格）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
git pull --ff-only
export TRUNK_TARGET_STEP=60
export BRANCH_STEP=60
export BRANCH_STEPS=90
export STAGES="prep trunk pool_base pool_base2 pool_student heldout_prefix"
bash scripts/colab/run_branch_refresh.sh
```

产物：

- trunk：`/content/branch_refresh_work/trunk/step_0060`（含 `optimizer.pt`）
- C 池：`pools/student_step0060/`
- 留出生成：`heldout/step0060_rollouts.jsonl`
- 留出前缀 + 教师缓存：`prefixes/student_step0060.jsonl`、
  `prefixes/student_step0060_teacher_top128.npz`
- branchpoint 评分：`runs/step0060/accuracy/branchpoint.json`

老 runtime 如果已有 `pools/base_resampled` / `pools/base_resampled2`，这两个
stage 会跳过，B/B2 与 100 步那两轮用**同一批 base 轨迹**；新 runtime 会按
原 seed 重采。

### 13b — RKL 臂（A/B/B2/C）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export TRUNK_TARGET_STEP=60
export BRANCH_STEP=60
export BRANCH_STEPS=90
export LOSS=rkl
export RUN_SUFFIX=
export BRANCHES="A B B2 C"
export STAGES="branch_A branch_B branch_B2 branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

产物在 `runs/step0060/`，同步到
`MyDrive/outputs/branch_refresh_20261201/results/step0060/`。

### 13c — FKL 臂（A/B/C）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export TRUNK_TARGET_STEP=60
export BRANCH_STEP=60
export BRANCH_STEPS=90
export LOSS=fkl
export RUN_SUFFIX=_fkl
export BRANCHES="A B C"
export STAGES="heldout_prefix branch_A branch_B branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

FKL 臂复用同一个 `step_0060` trunk 和同一批池/前缀，只把分支 loss 换成 FKL；
`heldout_prefix` 会把同一批 `student_step0060` 前缀重新写一遍（内容相同），
并把 branchpoint 评分写进 `runs/step0060_fkl/accuracy/`，这样 FKL 报告里
也有 branchpoint 对照。产物在 `runs/step0060_fkl/`，同步到
`.../results/step0060_fkl/`。

### 注意

- 90 pass 是**等 token 预算**，不是等步数：A 90 步；复用 12-02 的池时
  B 约 98、B2 约 85 步；C 的步数取决于 `step_0060` 下 C 池的长度（100 步时
  同预算约 40 步）。
- 与 100 步那两轮相比，这一轮同时改了分叉点和分支预算（但 trunk+branch
  总 token 对齐到 13.02M），所以 60 vs 100 的差异不能单独归因于分叉点；
  但 RKL vs FKL 两臂之间仍是受控对照。
- 老 runtime 的 `trunk/step_0100` 不会被覆盖：trunk stage 会从 base 重新训到
  step 60（没有 step<60 的 checkpoint 可 resume），另存 `step_0060`。
- 如果新 runtime 上重采了 B/B2 池，B/B2 与 100 步那两轮不是同一批轨迹；
  B−B2 仍可估计 base 采样波动，但跨分叉点的 B 对比会多一层池抽样噪声。

---

## 常用覆盖

| 变量 | 默认 | 作用 |
|---|---|---|
| `WORK_ROOT` | `/content/branch_refresh_work` | 大文件（trunk ckpt、pool、eval npz） |
| `OUT_ROOT` | `MyDrive/outputs/branch_refresh_20261201` | 小结果同步目录 |
| `TRUNK_TARGET_STEP` | 100 | trunk 训练到第几步 |
| `BRANCH_STEP` | 100 | 从哪个 trunk step 分叉 |
| `BRANCH_STEPS` | 50 | 分支 token 预算 = 50 × A 池一个 pass |
| `BRANCH_TOKENS` | 自动 | 直接指定 token 预算 |
| `LOSS` | `rkl` | 分支训练 loss：`rkl` / `fkl` / `rkl_fkl` |
| `FKL_WEIGHT` | 1.0 | `LOSS=rkl_fkl` 时的 FKL 权重 |
| `TRUNK_LOSS` | `rkl` | trunk 训练 loss（受控对比时保持 rkl） |
| `RUN_SUFFIX` | 空 | 输出目录后缀，如 `_fkl` → `runs/step0100_fkl` |
| `BRANCHES` | `A B C` | 训练/评分/分析哪些分支；B2 用 `A B2 C` 或 `A B B2 C` |
| `POOL2_SAMPLES` | 64 | B2 重采样每题多少条候选（配长度匹配可设 128） |
| `POOL2_SEED` | 1 | B2 重采样的 vLLM seed |
| `LR` / `BS` / `SEED` | 3e-6 / 64 / 0 | trunk 与各分支共用 |
| `TOPK` | 128 | 教师缓存与 KL 估计的 top-K |
| `POOL_SAMPLES` | 64 | B/C 每题生成多少条候选 |
| `HELDOUT_PER_CLUSTER` | 2 | 留出题数（×16 簇） |
| `HELDOUT_SAMPLES` | 8 | 留出题每题自由生成条数 |
| `STAGES` | 全部 | 只跑指定 stage |

## 说明

- **为什么先建 trunk**：仓库里现有 checkpoint 都没有保存优化器状态；
  且 A 分支要求“继续同一批冻结轨迹”，所以用一个受控 trunk 同时产生
  分叉点与 A 的精确延续。
- **为什么用 token 预算**：A 池每个完整 pass 是 86,803 个 response token；
  B/C 池总长度不同，按 token 而不是步数对齐，保证三条分支消耗相同监督量。
- **loss**：默认全词表 RKL；`LOSS=fkl` 训练 FKL，`LOSS=rkl_fkl` 训练
  RKL + `FKL_WEIGHT`×FKL；都按 step 内 response token 数取均值。另一个方向
  仍记录在日志/评估里，作为覆盖/尖锐度诊断。
- **KL 估计**：教师 top-128 + 学生 top-128 的并集，尾部使用均匀 floor；
  实测教师/学生在 top-60 上的覆盖已 >0.99，top-128 误差可忽略。
- **单轮限制**：每轮只训练一种 loss 配置；留出题只有 16 个簇，正确率的
  question-clustered CI 会较宽。
