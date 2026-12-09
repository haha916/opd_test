# 固定轨迹 260 步 FKL 曲线（Colab cells）

与正在另一台 VM 上跑的 RKL 400 步（`fixedtraj_curve400_20261207`）**协议
完全一致，只把损失换成 FKL、总步数定为 260**：同固定轨迹池
（multiquery_fixed_20261109）、同 lr 3e-6 / bs 64 / seed 0、同评测协议
（aime24/25/amc23，n=4，32k，**T=1.0/top_p=1.0/top_k=-1**，non-thinking）
⇒ 两臂曲线逐点可比。

- 前 100 步不评测、不留快照；step 100/120/…/240 存快照，step_260 收尾
  自动存——评测点 = base + step_100…step_260 每 20 步共 **10 个**；
- 每点评完打印一行（macro + 三基准得分 + 平均生成长度），评完一个
  推一次 opd_test（`colab_results/fixedtraj_curve260_fkl_20261208/`），
  runtime 被删不丢已完成的点；
- 不挂 Drive，产物只在 notebook 直显 + 推 git。

Cell 0 环境 → Cell 1 token → Cell 2 一键运行。A100 预计 **17–22h**
（训练 ~1.5h + 10 点评测，每点实测约 1–2h），大概率跨 session，
断点续跑照旧。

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
  "$REPO/scripts/colab/run_fixedtraj_curve260_fkl_20261208.sh" \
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

## Cell 2 — 一键运行（FKL 260 步 + 逐点评测 + 实时打印 + 自动推 git）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation

PYTHON=/content/verl_env/bin/python bash scripts/colab/run_fixedtraj_curve260_fkl_20261208.sh

echo
echo "================ SCORE CURVE (fkl 260) ================"
cat "/content/outputs/fixedtraj_curve260_fkl_20261208/eval/fkl/curve.csv" 2>/dev/null || echo "(pending)"
```

顺序：base 评测（推 git）→ FKL 训 260 步（快照 100…240 + 260）→
逐点评测（**每点完成即打印一行，含生成长度**，评完一个推一次 git、
删一个快照）→ 汇总曲线 → 收尾。

每行格式：
`[curve] fkl step_0100  macro=0.xxxx  aime24=0.xxxx aime25=0.xxxx amc23=0.xxxx  len24/25/23=xxxx/xxxx/xxxx`

## 断点与恢复

- **同一 VM 内重跑 Cell 2**：已评测点跳过（看 `all_summary.json`）；
  训练中断则该臂从头重训（~1.5h）；臂完成后由 `.arm_done` 哨兵标记，
  重跑直接跳过。
- **runtime 被删**：重跑 Cell 0 → 1 → 2 从头开始；已推 git 的点不丢
  （`github.com/haha916/opd_test` →
  `colab_results/fixedtraj_curve260_fkl_20261208/` 可查进度）。
- **磁盘**：训练期间 9 个快照并存需 ~56G，脚本开跑时预检、不够直接
  报错；如需缩密度可
  `SAVE_STEPS="100,180,260" bash scripts/colab/run_fixedtraj_curve260_fkl_20261208.sh`。
- 手动补传：重跑 Cell 1 后
  `RESULT_DIR=/content/outputs/fixedtraj_curve260_fkl_20261208 bash scripts/colab/push_fixedtraj_results.sh`。

## 输出

- notebook：逐点得分+长度行、最终 curve 表；
- VM：`/content/outputs/fixedtraj_curve260_fkl_20261208/eval/fkl/`
  （`curve.csv` 含 `*_len` 列、`metrics.jsonl` 逐步 loss/KL、日志）；
- git：`opd_test` → `colab_results/fixedtraj_curve260_fkl_20261208/`
  （小件 + 日志尾，不含逐样本 jsonl）。
