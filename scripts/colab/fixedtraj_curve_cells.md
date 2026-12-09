# 固定轨迹 100 步得分曲线（RKL/FKL 两臂）：Colab cells

固定 64 条轨迹上 `--all-positions` 训练 100 步（lr 3e-6、batch 64、
seed 0，学生 Qwen3-1.7B ← 老师 Qwen3-4B-Instruct-2507），每 10 步存
快照；base + step_010…step_100 共 11 个点逐个用 vLLM 打分
（aime24/25/amc23，n=4，32k tokens，**T=1.0 / top_p=1.0 / top_k=-1**，
non-thinking）。

**不挂 Drive、notebook 直显**：每点评完立刻打印一行得分
（`[curve] rkl step_010 macro=… aime24=… …`），每臂结束打印累计曲线
表。设了 token（Cell 1）的话，**base 和每臂跑完自动推回
opd_test 仓库**（`colab_results/fixedtraj_curve_20261206/`），runtime
被删也不丢已完成的部分。

Cell 0 环境 → Cell 1 token → Cell 2 一键运行。建议优先选 A100
runtime；全部跑完约 6–10h（A100）/ 12h+（L4）。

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

环境和模型由这一格建立，不会重复安装；固定轨迹数据随 repo 一起
clone，无需额外下载。

## Cell 1 — GitHub token（结果自动推回 opd_test 用，可跳过）

```python
import os

# 首选：Colab Secrets——左侧钥匙图标添加 secret，名字必须叫 GITHUB_TOKEN，
# 值为对 haha916/opd_test 有 Contents 写权限的 token
# （细粒度 PAT 选 Repositories -> haha916/opd_test -> Contents: Read and write）
try:
    from google.colab import userdata
    os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
    print("GITHUB_TOKEN loaded from Colab secret")
except Exception:
    from getpass import getpass
    os.environ["GITHUB_TOKEN"] = getpass("GitHub token (input hidden): ")
```

不设 token 也能跑（Cell 2 只是不上传）；设了之后 base 评完和每臂
跑完会自动 commit+push 到 `opd_test` 的
`colab_results/fixedtraj_curve_20261206/`。

## Cell 2 — 一键运行（训练两臂 + 逐 checkpoint 评测 + 实时打印 + 自动推 git）

```bash
%%bash
set -uo pipefail
cd /content/OPSD_OnPolicyDistillation

PYTHON=/content/verl_env/bin/python bash scripts/colab/run_fixedtraj_curve_20261206.sh

echo
echo "================ SCORE CURVES ================"
for arm in rkl fkl; do
  echo "--- $arm ---"
  cat "/content/outputs/fixedtraj_curve_20261206/eval/$arm/curve.csv" 2>/dev/null || echo "(pending)"
done
```

这一格按顺序执行（每步都有断点跳过，得分边跑边打印）：

1. **base step_000 评测**：只跑一次，两臂共用，评完推一次 git；
2. **TRAIN rkl**：固定轨迹 100 步，每 10 步存快照（逐步
   loss/RKL/FKL 记在 `metrics.jsonl`）；
3. **EVAL rkl**：step_010…step_100 逐个 vLLM 打分（每个点约
   20–40 分钟），**每点完成即打印一行**：
   `[curve] rkl step_010  macro=0.2133  aime24=… aime25=… amc23=…`；
4. **CURVE rkl**：打印该臂累计表 → **推 git** → 删该臂快照释放磁盘；
5. **TRAIN/EVAL/CURVE fkl**：同上；最后打印两臂最终曲线。

## 断点与恢复

- **同一 VM 内**（重新执行 Cell 2、短暂断连后重连）：自动跳过已
  完成的评测点和已训完的臂；评测中断从第一个缺
  `all_summary.json` 的点继续；训练中断则该臂从 step 1 重训
  （约 45 分钟–2 小时，视 GPU）。
- **runtime 被删除**（一切重置）：重跑 Cell 0 → Cell 1 → Cell 2，
  从头开始；**已推到 git 的部分不丢**（去
  `github.com/haha916/opd_test` 看 `colab_results/fixedtraj_curve_20261206/`
  就知道跑到哪了）。若中断时 token 没设，重新跑完 Cell 2 会把已有
  结果补推上去。
- 想只跑单臂：`ARMS="fkl" bash scripts/colab/run_fixedtraj_curve_20261206.sh`。
- 手动补传（任何时候，重跑 Cell 1 之后）：
  `bash scripts/colab/push_fixedtraj_results.sh`。

## 输出

notebook 内：逐点得分行 + 每臂累计表 + 最终两臂曲线。

VM 本地：`/content/outputs/fixedtraj_curve_20261206/`（完整产物）。

git 仓库（设了 token 才有）：`opd_test` 的
`colab_results/fixedtraj_curve_20261206/`——只含小件（各
`*_summary.json`、`curve.csv/json`、`metrics.jsonl`、`train_config.json`
+ 日志尾部），不含逐样本生成文本（`<bench>.jsonl`，几十 MB/点）。

`curve.csv` 每行一个 checkpoint：`tag, macro_acc, macro_pass, aime24_acc,
aime25_acc, amc23_acc, …`。
