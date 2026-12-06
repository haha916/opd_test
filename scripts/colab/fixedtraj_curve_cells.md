# 固定轨迹 100 步得分曲线（RKL/FKL 两臂）：Colab cells

固定 64 条轨迹上 `--all-positions` 训练 100 步（lr 3e-6、batch 64、
seed 0，学生 Qwen3-1.7B ← 老师 Qwen3-4B-Instruct-2507），每 10 步存
快照；base + step_010…step_100 共 11 个点逐个用 vLLM 打分
（aime24/25/amc23，n=4，32k tokens，**T=1.0 / top_p=1.0 / top_k=-1**，
non-thinking），最后汇总成得分曲线。

Cell 0 mount → Cell 1 环境（模型和数据）→ Cell 2 一键运行。
建议优先选 A100 runtime；全部跑完约 6–10h（A100）/ 12h+（L4），
中断后从断点继续（见文末）。

## Cell 0 — mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

## Cell 1 — 建立环境（模型和数据）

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

环境和模型由这一格建立，不会重复安装；固定轨迹数据随 repo 一起
clone，无需额外下载。

## Cell 2 — 一键运行（训练两臂 + 逐 checkpoint 评测 + 汇总曲线）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation

PYTHON=/content/verl_env/bin/python bash scripts/colab/run_fixedtraj_curve_20261206.sh

echo
echo "================ SCORE CURVES ================"
for arm in rkl fkl; do
  echo "--- $arm ---"
  cat "/content/drive/MyDrive/outputs/fixedtraj_curve_20261206/eval/$arm/curve.csv" 2>/dev/null || echo "(pending)"
done
```

这一格按顺序执行（每步都有断点跳过）：

1. **base step_000 评测**：只跑一次，两臂共用；
2. **TRAIN rkl**：固定轨迹 100 步，每 10 步存快照（`metrics.jsonl`
   逐步记录 loss/RKL/FKL，训练完拷到 Drive）；
3. **EVAL rkl**：step_010…step_100 逐个 vLLM 打分（每个点约
   20–40 分钟），JSON 即时写 Drive；
4. **COLLECT rkl** → 出 `curve.csv`，然后删该臂快照释放磁盘；
5. **TRAIN/EVAL/COLLECT fkl**：同上。

## 断点与恢复

Colab 超时/断连后：重跑 Cell 1 → 重跑 Cell 2，会自动跳过已完成部分：

- 每个评测点的 `all_summary.json` 写在 Drive，重跑直接跳过；
- 已训完的臂（本地 `step_0100` 在）跳过训练；训练中断则该臂从
  step 1 重训（约 45 分钟–2 小时，视 GPU）；
- 评测中断从第一个缺 `all_summary.json` 的点继续；
- 想只跑单臂：`ARMS="fkl" bash scripts/colab/run_fixedtraj_curve_20261206.sh`。

注意：**中途重启后先跑完 Cell 1 再跑 Cell 2**；Cell 2 幂等。

## 输出

```
/content/drive/MyDrive/outputs/fixedtraj_curve_20261206/
├── eval/
│   ├── base/step_000/all_summary.json        # base，两臂共用
│   ├── rkl/step_000…step_100/all_summary.json
│   ├── rkl/curve.csv / curve.json / metrics.jsonl / train_config.json
│   ├── fkl/step_000…step_100/all_summary.json
│   └── fkl/curve.csv / curve.json / metrics.jsonl / train_config.json
└── logs/  （训练与逐点评测日志、run_*.log 总日志）
```

`curve.csv` 每行一个 checkpoint：`tag, macro_acc, macro_pass, aime24_acc,
aime25_acc, amc23_acc, …`。本地分析时把整个 `eval/` 目录拉回来即可。
