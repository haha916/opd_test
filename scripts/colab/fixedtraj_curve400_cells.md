# 固定轨迹 400 步 RKL：生成长度观察（Colab cells）

上一轮（fixedtraj_curve_20261206，100 步 RKL/FKL）发现**生成长度随
训练持续增长**。本轮把 RKL 臂拉到 **400 步**继续观察：

- 前 100 步不评测、不留快照；step 100/120/…/380 存快照，step_400 收尾
  自动存——评测点 = base + step_100…step_400 每 20 步共 **17 个**；
- 训练参数与固定轨迹线完全一致（`--all-positions`，lr 3e-6、bs 64、
  seed 0，1.7B←4B-Instruct）；同 seed ⇒ 前 100 步复现上一轮轨迹，
  两轮曲线可直接拼着看；
- 评测协议同上一轮（aime24/25/amc23，n=4，32k，
  **T=1.0/top_p=1.0/top_k=-1**，non-thinking）；每点打印一行，**带
  三个基准的平均生成长度** `len24/25/23=…`（正是要观察的量）；
- 不挂 Drive；设了 token（Cell 1）则 **base 和每个点评完都自动推回
  opd_test**（`colab_results/fixedtraj_curve400_20261207/`），runtime
  被删不丢已完成的点。

Cell 0 环境 → Cell 1 token → Cell 2 一键运行。A100 预计 10–15h
（训练 ~3–4h + 17 点评测 6–11h），大概率跨 session，断点续跑照旧。

## Cell 0 — 建立环境（模型和数据）

```bash
%%bash
set -uo pipefail

REPO=/content/OPSD_OnPolicyDistillation
VENV=/content/verl_env
MODELS=/content/models
DATA=/content/data

# 1) repo（含 colab_data/multiquery_fixed_20261109 固定轨迹数据）
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" pull --ff-only || true
else
  git clone --depth 1 --branch main https://github.com/haha916/opd_test.git "$REPO" || exit 1
fi
git -C "$REPO" log --oneline -1

# 2) venv + vLLM / transformers（含 flash-attn 预编译轮子，装不上自动用 SDPA）
if [ ! -x "$VENV/bin/python" ]; then
  REPO_DIR="$REPO" VENV_DIR="$VENV" MODEL_ROOT="$MODELS" DATA_DIR="$DATA" \
  INSTALL_ENV=1 DOWNLOAD_MODELS=0 PREPARE_DATA=0 RUN_PIPELINE=0 \
    bash "$REPO/scripts/colab/bootstrap_colab.sh" || exit 1
fi

# 3) student Qwen3-1.7B + teacher Qwen3-4B-Instruct-2507
if [ ! -f "$MODELS/Qwen3-1.7B/config.json" ] || \
   [ ! -f "$MODELS/Qwen3-4B-Instruct-2507/config.json" ]; then
  PYTHON="$VENV/bin/python" MODEL_ROOT="$MODELS" \
  STUDENT_ID=Qwen/Qwen3-1.7B \
  TEACHER_ID=Qwen/Qwen3-4B-Instruct-2507 \
    bash "$REPO/scripts/utils/download_qwen3_models.sh" || exit 1
fi

# 4) 评测集 parquet（aime24/25/amc23）
if [ ! -f "$DATA/grpo_processed/val_aime24.parquet" ] || \
   [ ! -f "$DATA/grpo_processed/val_aime25.parquet" ] || \
   [ ! -f "$DATA/grpo_processed/val_amc23.parquet" ]; then
  REPO_DIR="$REPO" VENV_DIR="$VENV" MODEL_ROOT="$MODELS" DATA_DIR="$DATA" \
  INSTALL_ENV=0 DOWNLOAD_MODELS=0 PREPARE_DATA=1 RUN_PIPELINE=0 \
    bash "$REPO/scripts/colab/bootstrap_colab.sh" || exit 1
fi

# 5) self-check
echo
echo "=== setup check ==="
for f in \
  "$VENV/bin/python" \
  "$REPO/colab_data/multiquery_fixed_20261109/teacher_logp.jsonl" \
  "$REPO/colab_data/multiquery_fixed_20261109/selected_64.json" \
  "$MODELS/Qwen3-1.7B/config.json" \
  "$MODELS/Qwen3-4B-Instruct-2507/config.json" \
  "$DATA/grpo_processed/val_aime24.parquet" \
  "$DATA/grpo_processed/val_aime25.parquet" \
  "$DATA/grpo_processed/val_amc23.parquet"; do
  [ -e "$f" ] && echo "OK   $f" || { echo "MISS $f"; exit 1; }
done
"$VENV/bin/python" -c "import torch, transformers, vllm; print('env OK')"
```

## Cell 1 — GitHub token（结果自动推回 opd_test，可跳过）

```python
import os

# 首选：Colab Secrets——左侧钥匙图标，secret 名必须叫 GITHUB_TOKEN
# （对 haha916/opd_test 有 Contents: Read and write 权限的 token）
try:
    from google.colab import userdata
    os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
    print("GITHUB_TOKEN loaded from Colab secret")
except Exception:
    from getpass import getpass
    os.environ["GITHUB_TOKEN"] = getpass("GitHub token (input hidden): ")
```

Colab Secrets 是账号级的，新 runtime 仍然有效。不设也能跑（只是不上传）。

## Cell 2 — 一键运行（RKL 400 步 + 逐点评测 + 实时打印 + 自动推 git）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation

PYTHON=/content/verl_env/bin/python bash scripts/colab/run_fixedtraj_curve400_20261207.sh

echo
echo "================ SCORE CURVE (rkl 400) ================"
cat "/content/outputs/fixedtraj_curve400_20261207/eval/rkl/curve.csv" 2>/dev/null || echo "(pending)"
```

顺序：base 评测（推 git）→ RKL 训 400 步（快照 100…380 + 400）→
逐点评测（**每点完成即打印一行，含生成长度**，评完一个推一次 git、
删一个快照）→ 汇总曲线 → 收尾。

每行格式：
`[curve] rkl step_0100  macro=0.2133  aime24=0.2000 aime25=0.2333 amc23=0.2750  len24/25/23=3456/3789/2100`

## 断点与恢复

- **同一 VM 内重跑 Cell 2**：已评测点跳过（该点快照已删，看
  `all_summary.json`）；训练中断则该臂从头重训（~3–4h）；
  臂完成后由 `.arm_done` 哨兵标记，重跑直接跳过。
- **runtime 被删**：重跑 Cell 0 → 1 → 2 从头开始；已推 git 的点不丢
  （`github.com/haha916/opd_test` → `colab_results/fixedtraj_curve400_20261207/`
  可查进度）。
- **磁盘**：训练期间 16 个快照并存需 ~55G，脚本开跑时预检、不够直接
  报错；若 Colab 盘太小，可缩评测密度，例如
  `SAVE_STEPS="100,200,300,380" bash scripts/colab/run_fixedtraj_curve400_20261207.sh`。
- 手动补传：重跑 Cell 1 后 `bash scripts/colab/push_fixedtraj_results.sh`。

## 输出

- notebook：逐点得分+长度行、最终 curve 表；
- VM：`/content/outputs/fixedtraj_curve400_20261207/eval/rkl/`
  （`curve.csv` 含 `*_len` 列、`metrics.jsonl` 逐步 loss/KL、日志）；
- git：`opd_test` → `colab_results/fixedtraj_curve400_20261207/`
  （小件 + 日志尾，不含逐样本 jsonl）。

`curve.csv` 每行一个 checkpoint：`tag, macro_acc, aime24_acc, …,
aime24_len, aime25_len, amc23_len, …`——长度列就是本轮的主观察量。
