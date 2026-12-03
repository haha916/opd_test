# 轨迹刷新 · 30 步分叉点 + 30 pass 分支预算（fresh Colab runbook）

日期：2026-12-03
代码/数据：`haha916/opd_test` main（clone/pull 到包含本文件的最新 commit）
执行脚本：`scripts/colab/run_branch_refresh.sh`

这份 runbook 从**全新 Colab runtime** 开始，包含环境、模型、数据、trunk、
B/B2/C 池、留出前缀、RKL/FKL 两臂训练、accuracy 和报告的全流程。
输入全部来自 git，**不需要上传任何数据到 Drive**；Drive 只用于同步小结果。

---

## 设计

**每条 loss 是一条完整管线**（2026-12-03 修正：此前 FKL 臂错挂在 RKL trunk
上，只换分支 loss，那样测的是「RKL 学生切到 FKL」，不是完整 FKL 训练）：

- **RKL 臂**（`RUN_SUFFIX=`）：base → RKL trunk 30 步 → RKL branchpoint
  → A / B / B2 / C（RKL 分支训练）
- **FKL 臂**（`RUN_SUFFIX=_fkl`）：base → **FKL trunk 30 步** → FKL
  branchpoint → A / B / C（FKL 分支训练）

轮次历史：12-02 = 100 步/50 pass；12-03 上半 = 60 步/60 pass（RKL 臂已出
结果）；**本轮 = 30 步/30 pass**（分叉点提早，检查旧轨迹在更早处是否还有
可学空间，同时分支预算减半加快迭代）。

两臂各有自己的 trunk、branchpoint、C 池和 `student_*` 留出前缀；跨臂共享的
只有 loss 无关的输入：A 池（64 条冻结 base 轨迹）、B/B2 池（base 模型重采
样，与 trunk loss 无关）、32 道留出题、`train_prefix*` 教师缓存。

| 分支 | 训练数据 | 回答的问题 |
|---|---|---|
| A | 继续原 64 条冻结 base 轨迹（`selected_64`） | 同一批教师信号还有多少可学？ |
| B | base 在同样 16 题上重采 64 条，冻结 | 单纯换新轨迹能带来多少？ |
| B2 | base 再独立重采 64 条（seed 1），冻结 | B 的抽样波动有多大？（仅 RKL 臂） |
| C | 本臂 branchpoint 学生在同样 16 题上重采 64 条，冻结 | on-policy 贴合当前学生额外值多少？ |

分支 token 预算：**30 pass × 86,803 = 2,604,090 token**。pass 是 A 池 64
条轨迹完整过一遍；按 token 对齐而不是按步数对齐。预计分支步数：A 恰好
30；B/B2 每 pass 约 92.7k token、约 28–29 步；C 视本臂 branchpoint 的 C 池
长度而定（60 步轮的 C 池同预算折半约 10–11 步）。

测量：每条分支在 0/20/40/60/80/100% token 预算处，在

- `train` 前缀（原 64 条 base 轨迹）上测师生 KL；
- `student` 前缀（**本臂 branchpoint** 学生在 32 道留出题上的 256 条
  rollout）上测 KL；

并测每条分支终点的留出题自由生成正确率（32 题 × 8 条）。

**注意**：与 60 步那轮相比，本轮同时改了分叉点（60→30）和分支预算
（60→30 pass），60 vs 30 的差异不能单独归因于分叉点；100/60/30 三轮之间
同理。两臂各自是完整管线，臂内 A/B/B2/C 对比仍受控；跨臂（RKL 臂 vs FKL
臂）同时包含 trunk loss 的差异——两个 branchpoint 之间的差（acc、KL 基线）
本身就是「RKL trunk vs FKL trunk」的测量结果，而不是要被除掉的噪声。

---

## 前提

- GPU 显存 ≥24 GB；A100 40 GB 最稳（teacher 4B + student 1.7B + AdamW
  状态约 18 GB，另加激活）。
- 预计 4–6 小时（trunk 30 步 + 30 pass 分支，比 60 步轮约减半）；trunk 的
  `optimizer.pt` 约 7 GB，默认在 Colab 本地
  `/content/branch_refresh_work`，**中途不要重启 runtime**。
- 如果想复用 100 步那轮的 B/B2 池，使用同一个还活着的旧 runtime；新
  runtime 会按原 seed 重采，池子不会逐条相同（见文末说明）。

---

## Cell 0 — mount Drive（只用于结果同步）

```python
from google.colab import drive
drive.mount('/content/drive')
```

## Cell 1 — fresh runtime setup + 代码/模型/数据检查

新 runtime 的 `/content` 是空的。这一格 clone/pull repo、建
`/content/verl_env`、下载 Qwen3-1.7B 和 Qwen3-4B-Instruct-2507、安装
scikit-learn，并检查 git 里的实验 assets。已有环境会自动跳过。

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
  echo "不要上传数据到 Drive，直接重新 git pull --ff-only。"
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

确认 `git log` 里有本轮 runbook 的提交（`git pull --ff-only` 后 main 的最新提交）。

---

## Cell 2 — RKL 臂准备：RKL trunk 30 + B/B2/C 池 + 留出前缀

这一格跑 RKL 臂（`RUN_SUFFIX=` 为默认）的全部输入：RKL trunk、C 池、留出
前缀，以及两臂共享的 loss 无关输入（B/B2 池、留出题、train 前缀缓存）。

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export TRUNK_TARGET_STEP=30
export BRANCH_STEP=30
export BRANCH_STEPS=30
export STAGES="prep trunk pool_base pool_base2 pool_student heldout_prefix"
bash scripts/colab/run_branch_refresh.sh
```

各 stage 做什么（RKL 臂命名空间，`RUN_SUFFIX=` 空）：

| stage | 产物 |
|---|---|
| `prep` | `heldout/heldout_queries.json`（32 道留出题，两臂共享）、`prefixes/train_prefix*`（原 64 条前缀 + 教师 top-128，两臂共享）、`prefixes/seed.json` |
| `trunk` | `trunk/step_0030/`（**RKL** trunk：HF 权重 + tokenizer + `optimizer.pt` + rng state） |
| `pool_base` | `pools/base_resampled/`（B 池，16 题 × 64 条候选 → 选 64，两臂共享） |
| `pool_base2` | `pools/base_resampled2/`（B2 池，同样流程，`POOL2_SEED=1`，两臂共享） |
| `pool_student` | `pools/student_step0030/`（RKL 臂 C 池，从 RKL step_0030 学生采样） |
| `heldout_prefix` | `heldout/step0030_rollouts.jsonl`、`prefixes/student_step0030*`、`runs/step0030/accuracy/branchpoint.json`（RKL branchpoint） |

- 老 runtime 如果已有 `pools/base_resampled` / `pools/base_resampled2`，这两个
  stage 会跳过，B/B2 与 100 步那两轮用同一批 base 轨迹。
- 新 runtime 没有池子，会按原 seed 重采；`pool_student` 一定从新的
  RKL `step_0030` 生成。
- trunk 会从 base 重新训到 step 30（loss = RKL）。旧 runtime 里已有的
  `step_0100`/`step_0060` 不会被复用也不会被覆盖（trunk stage 只找 < 目标
  步数的 checkpoint 续训，60 > 30 所以从 base 重训），另存 `step_0030`。

预计耗时：trunk ~10 min，C 池 ~25 min，其余合计 ~10 min。

## Cell 2b — 检查 30 步分叉点和 token 预算

跑分支前先确认关键文件都在、预算确实是 30 pass：

```bash
%%bash
set -euo pipefail
W=/content/branch_refresh_work
PY=/content/verl_env/bin/python

for f in \
  "$W/trunk/step_0030/config.json" \
  "$W/trunk/step_0030/optimizer.pt" \
  "$W/pools/base_resampled/state_diversity/selected_64.json" \
  "$W/pools/base_resampled2/state_diversity/selected_64.json" \
  "$W/pools/student_step0030/state_diversity/selected_64.json" \
  "$W/prefixes/student_step0030.jsonl" \
  "$W/prefixes/student_step0030_teacher_top128.npz"; do
  [ -e "$f" ] && echo "OK   $f" || { echo "MISS $f"; exit 1; }
done

"$PY" - "$W/prefixes/seed.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
tpp = d["tokens_per_pass"]
budget = d["branch_token_budget"]
print(f"tokens_per_pass={tpp}")
print(f"branch_token_budget={budget}")
assert budget == 30 * tpp, (budget, 30 * tpp)
print("OK: 30 pass budget")
PY
```

---

## Cell 3 — RKL 臂（A/B/B2/C）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export TRUNK_TARGET_STEP=30
export BRANCH_STEP=30
export BRANCH_STEPS=30
export LOSS=rkl
export RUN_SUFFIX=
export BRANCHES="A B B2 C"
export STAGES="branch_A branch_B branch_B2 branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

产物：

- 训练/评估：`/content/branch_refresh_work/runs/step0030/`
- 报告：`runs/step0030/results/REPORT_zh.md`、`analysis.json`
- 小结果同步到
  `MyDrive/outputs/branch_refresh_20261201/results/step0030/`

分支 stage 可断点续跑：已有 `final.json` 的分支会跳过。accuracy 阶段会为
每条分支重新生成 256 条留出题 rollout 并评分。

## Cell 4 — FKL 臂（完整管线：FKL trunk → A/B/C）

FKL 臂是**独立的一条完整管线**（2026-12-03 修正）：自己的 FKL trunk
（`trunk_fkl/`，从 base 用 FKL 训 30 步）、自己的 FKL branchpoint、自己的
C 池（`pools/student_step0030_fkl/`）和留出前缀
（`prefixes/student_step0030_fkl*`）。只复用 loss 无关的 B/B2 池、留出题和
train 前缀缓存（Cell 2 已备好，`pool_base*` 不在 stages 里所以直接复用）。

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation
export TRUNK_TARGET_STEP=30
export BRANCH_STEP=30
export BRANCH_STEPS=30
export LOSS=fkl
export TRUNK_LOSS=fkl
export RUN_SUFFIX=_fkl
export BRANCHES="A B C"
export STAGES="trunk pool_student heldout_prefix branch_A branch_B branch_C accuracy analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

跑完可以快速自检 FKL 臂命名空间确实独立：

```bash
%%bash
set -euo pipefail
W=/content/branch_refresh_work
for f in "$W/trunk_fkl/step_0030/optimizer.pt" \
         "$W/pools/student_step0030_fkl/state_diversity/selected_64.json" \
         "$W/prefixes/student_step0030_fkl_teacher_top128.npz" \
         "$W/runs/step0030_fkl/accuracy/branchpoint.json"; do
  [ -e "$f" ] && echo "OK   $f" || { echo "MISS $f"; exit 1; }
done
```

注意：**不要**在设了 `RUN_SUFFIX=_fkl` 时把 `pool_student`/`heldout_prefix`
指向旧的非 `_fkl` 产物——那是 RKL trunk 的东西，混用会回到之前做错的
「RKL 学生 + FKL 分支」设计。旧 runbook（Cell 4 只跑分支、复用别人的
trunk）已废弃。

产物：

- `runs/step0030_fkl/`（trunk_fkl → FKL branchpoint → A/B/C）
- 同步到 `MyDrive/outputs/branch_refresh_20261201/results/step0030_fkl/`
- FKL 臂报告里的 branchpoint 是 **FKL trunk step 30** 的学生，与 RKL 臂的
  branchpoint（RKL trunk step 30）不同——两者之差是 trunk loss 的效应。

---

## Cell 5 — 查看报告

```bash
%%bash
set -euo pipefail
echo "================ RKL (step0030) ================"
cat /content/branch_refresh_work/runs/step0030/results/REPORT_zh.md
echo
echo "================ FKL (step0030_fkl) ============"
cat /content/branch_refresh_work/runs/step0030_fkl/results/REPORT_zh.md
```

如果 Drive 同步成功，同样的文件在：

```
/content/drive/MyDrive/outputs/branch_refresh_20261201/results/step0030/
/content/drive/MyDrive/outputs/branch_refresh_20261201/results/step0030_fkl/
```

报告里会给出：

- 每条分支的步数 / token / train-prefix 与 student-prefix 的 RKL/FKL 曲线；
- 终点 A−B、A−C、B−C（RKL 臂还有 B2−B、B2−C）的 question-clustered
  bootstrap 95% CI；
- 留出题 sample acc / pass@k / maj@k 和 branchpoint。

---

## 断点续跑 / 复用旧 runtime

所有 stage 都可单独重跑，已完成的会跳过：

- runtime 在 Cell 2 中途挂了：重跑 Cell 2 即可；trunk/pool/prefix 已有则跳过。
- 分支训到一半挂了：重跑对应 Cell 3/4；已有 `final.json` 的分支跳过。
- 想复用 100 步那轮的 B/B2 池：在**同一个旧 runtime** 上跑，因为
  `/content/branch_refresh_work/pools/base_resampled*` 还在，Cell 2 会跳过。
  新 runtime 上会重新采样，B/B2 与 100 步那两轮不是逐条同一批轨迹。
- 老 runtime 的 `trunk/step_0100`、`trunk/step_0060` 不会被删除；Cell 2
  只会新增 `trunk/step_0030`（RKL trunk，本轮分叉点）。FKL 臂的 trunk 在
  独立的 `trunk_fkl/step_0030`，与 RKL trunk 互不影响。

如果只想补跑某一臂的分析（已有 eval npz）：

```bash
export BRANCH_STEP=30 BRANCH_STEPS=30
export LOSS=rkl RUN_SUFFIX= BRANCHES="A B B2 C"
export STAGES="analyze sync"
bash scripts/colab/run_branch_refresh.sh
```

---

## 注意

- **30 pass 是等 token 预算，不是等步数**：预计 A 30 步、B/B2 约 28–29
  步；C 的步数取决于本臂 branchpoint 下 C 池的长度（60 步轮 C 池每条轨迹
  最长、同预算更新次数最少的现象预计会复现）。
- 与 60/100 步那两轮相比，同时改了分叉点和分支预算，跨轮差异不能单独归因
  于分叉点。两臂各自是完整管线（RKL trunk vs FKL trunk），臂内 A/B/B2/C
  对比受控；跨臂差异包含 trunk loss 效应。
- **历史结果修正（2026-12-03）**：已跑的 `step0100_fkl` 与 `step0060_fkl`
  都是「RKL trunk → FKL 分支」，不能读作完整 FKL 管线的结果；FKL 臂按本
  runbook 整臂重跑。RKL 臂不受影响（它本来就是完整 RKL 管线）。
- C 池的响应最长，7168 截断比例也最高（100 步时约 45–47%）；C 的平均响应
  长度约为 B 的 2–2.5 倍，等 token 下更新次数更少。这是现有设计的已知
  caveat，长度匹配 B/C 对照是后续实验。
- 准确率只有 32 题 × 8 条、单 seed，question-clustered CI 很宽；几 pp 的
  差异不要直接解读。
- trunk 的 `optimizer.pt` 约 7 GB，默认在 `/content`；Colab 重启会丢，
  丢了就要从 base 重训 trunk。需要跨 session 时把 `WORK_ROOT` 指到 Drive
  （写入约 7 GB，较慢）。

---

## 常用覆盖

| 变量 | 本 runbook 取值 | 作用 |
|---|---|---|
| `TRUNK_TARGET_STEP` | 30 | trunk 训练到第几步 |
| `BRANCH_STEP` | 30 | 从哪个 trunk step 分叉 |
| `BRANCH_STEPS` | 30 | 分支 token 预算 = 30 × A 池一个 pass |
| `BRANCH_TOKENS` | 自动（2,604,090） | 直接指定 token 预算 |
| `LOSS` | `rkl` / `fkl` | 分支训练 loss，两臂分别设置 |
| `TRUNK_LOSS` | `rkl` / `fkl` | trunk 训练 loss，必须与臂一致（FKL 臂设 `fkl`） |
| `RUN_SUFFIX` | 空 / `_fkl` | 臂命名空间：输出目录 + 各自的 trunk/C 池/留出前缀 |
| `BRANCHES` | `A B B2 C` / `A B C` | 两臂分支集合 |
| `LR` / `BS` / `SEED` | 3e-6 / 64 / 0 | trunk 与分支共用 |
| `TOPK` | 128 | 教师缓存与 KL 估计的 top-K |
| `POOL_SAMPLES` | 64 | B/C 每题生成多少条候选 |
| `POOL2_SAMPLES` | 64 | B2 每题生成多少条候选 |
| `POOL2_SEED` | 1 | B2 的 vLLM seed |
| `HELDOUT_PER_CLUSTER` | 2 | 留出题数（×16 簇 = 32 题） |
| `HELDOUT_SAMPLES` | 8 | 留出题每题自由生成条数 |
| `WORK_ROOT` | `/content/branch_refresh_work` | 大文件 |
| `OUT_ROOT` | `MyDrive/outputs/branch_refresh_20261201` | 小结果同步目录 |
