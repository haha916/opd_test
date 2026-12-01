# 轨迹刷新三分支实验：Colab 执行单

设计：从同一个中期 checkpoint（模型 + AdamW 优化器状态）分叉，三条分支在
相同训练题目、loss（全位置 RKL）、token 归一化和训练 token 预算下各训一小段：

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

按其他 Colab runbook 的同一套流程，Cell 1 会在**新 runtime** 上：

- clone/pull `haha916/opd_test` main（本次实验代码已 push）
- 建 `/content/verl_env`（vLLM/verl，已有则跳过）
- 下载 `Qwen3-1.7B` 和 `Qwen3-4B-Instruct-2507`
- 下载 DAPO/评测数据并切出 `train_opd_5120.parquet`
- 安装 B/C 池选择需要的 `scikit-learn`

实验本身还需要 Drive 上这 4 个文件（**直接上传，不用压缩包**）：

```
/content/drive/MyDrive/outputs/multiquery_fixed_20261109/teacher_logp.jsonl
/content/drive/MyDrive/outputs/multiquery_fixed_20261109/state_diversity/selected_64.json
/content/drive/MyDrive/outputs/teacher_state_traj_20261109/prompts.pkl
/content/drive/MyDrive/outputs/diverse_queries_20261109.json
```

`prompts.pkl` 和 `diverse_queries_20261109.json` 是 restore 实验已经在用的
Drive 路径；前两个从 AutoDL 的 `outputs/multiquery_fixed_20261109/` 单独上传
到 Drive 对应目录即可。脚本会先找 Drive，找不到再回退到 repo 里的
`outputs/...`。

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

## Cell 1 — fresh runtime setup + 代码/模型/数据/Drive 检查

新 runtime 的 `/content` 是空的；这一格按其他 Colab runbook 的同一套流程
clone/pull repo、建 `/content/verl_env`、下载 Qwen3-1.7B 和
Qwen3-4B-Instruct-2507、准备 DAPO/评测数据、切出 `train_opd_5120.parquet`，
最后检查本实验需要的 Drive 文件。已有环境会自动跳过。

```bash
%%bash
set -euo pipefail
REPO=/content/OPSD_OnPolicyDistillation
VENV=/content/verl_env
MODELS=/content/models
DATA=/content/data
OUTPUT_ROOT=/content/drive/MyDrive/outputs
DATA_ROOT=$OUTPUT_ROOT/multiquery_fixed_20261109

# 1) repo
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" pull --ff-only || true
else
  git clone --depth 1 --branch main https://github.com/haha916/opd_test.git "$REPO"
fi
git -C "$REPO" log --oneline -1

# 2) venv + vLLM/verl（不下载模型/数据、不训练）
if [ ! -x "$VENV/bin/python" ]; then
  REPO_DIR="$REPO" VENV_DIR="$VENV" MODEL_ROOT="$MODELS" DATA_DIR="$DATA" \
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

# 4) DAPO + 评测数据（bootstrap 的 prepare_grpo_data）
if [ ! -f "$DATA/grpo_processed/train.parquet" ] \
   || [ ! -f "$DATA/grpo_processed/val_aime24.parquet" ]; then
  REPO_DIR="$REPO" VENV_DIR="$VENV" MODEL_ROOT="$MODELS" DATA_DIR="$DATA" \
  INSTALL_ENV=0 DOWNLOAD_MODELS=0 PREPARE_DATA=1 RUN_PIPELINE=0 \
    bash "$REPO/scripts/colab/bootstrap_colab.sh"
fi

# 5) 5120 OPD split（train_opd_5120.parquet；ground truth 用）
if [ ! -f "$DATA/grpo_processed/train_opd_5120.parquet" ]; then
  "$VENV/bin/python" "$REPO/src/data/split_opd_train.py" \
    --input "$DATA/grpo_processed/train.parquet" \
    --output-dir "$DATA/grpo_processed" \
    --opd-size 5120 --seed 42
fi

# 6) B/C 池的 state-diversity 选择需要 sklearn
"$VENV/bin/python" -m pip install -q scikit-learn

# 7) 自检：环境 + 代码 + 模型 + 数据 + Drive 训练池
echo
echo "=== setup check ==="
for f in \
  "$VENV/bin/python" \
  "$MODELS/Qwen3-1.7B/config.json" \
  "$MODELS/Qwen3-4B-Instruct-2507/config.json" \
  "$DATA/grpo_processed/train_opd_5120.parquet" \
  "$DATA/grpo_processed/val_aime24.parquet" \
  "$REPO/scripts/colab/run_branch_refresh.sh" \
  "$REPO/scripts/analysis/train_fixed_pool_branch_rkl.py" \
  "$DATA_ROOT/teacher_logp.jsonl" \
  "$DATA_ROOT/state_diversity/selected_64.json" \
  "$OUTPUT_ROOT/teacher_state_traj_20261109/prompts.pkl" \
  "$OUTPUT_ROOT/diverse_queries_20261109.json"; do
  [ -e "$f" ] && echo "OK   $f" || { echo "MISS $f"; exit 1; }
done

"$VENV/bin/python" -c "import numpy, torch, transformers, vllm, sklearn; print('env OK')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

如果这里 `MISS` 的是 `multiquery_fixed_20261109` 或 `teacher_state_traj_20261109`，
把这些文件按下面的 Drive 路径单独上传（不要打包）：

```
/content/drive/MyDrive/outputs/multiquery_fixed_20261109/teacher_logp.jsonl
/content/drive/MyDrive/outputs/multiquery_fixed_20261109/state_diversity/selected_64.json
/content/drive/MyDrive/outputs/teacher_state_traj_20261109/prompts.pkl
/content/drive/MyDrive/outputs/diverse_queries_20261109.json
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
- `train` 与 `student` 前缀上的 KL 曲线（tokens → mean RKL）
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

## 常用覆盖

| 变量 | 默认 | 作用 |
|---|---|---|
| `WORK_ROOT` | `/content/branch_refresh_work` | 大文件（trunk ckpt、pool、eval npz） |
| `OUT_ROOT` | `MyDrive/outputs/branch_refresh_20261201` | 小结果同步目录 |
| `TRUNK_TARGET_STEP` | 100 | trunk 训练到第几步 |
| `BRANCH_STEP` | 100 | 从哪个 trunk step 分叉 |
| `BRANCH_STEPS` | 50 | 分支 token 预算 = 50 × A 池一个 pass |
| `BRANCH_TOKENS` | 自动 | 直接指定 token 预算 |
| `LR` / `BS` / `SEED` | 3e-6 / 64 / 0 | trunk 与三条分支共用 |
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
- **loss**：全词表 RKL，按 step 内 response token 数取均值；FKL 只记录不反传。
- **KL 估计**：教师 top-128 + 学生 top-128 的并集，尾部使用均匀 floor；
  实测教师/学生在 top-60 上的覆盖已 >0.99，top-128 误差可忽略。
- **单轮限制**：只做 RKL，不混合 FKL；留出题只有 16 个簇，正确率的
  question-clustered CI 会较宽。
