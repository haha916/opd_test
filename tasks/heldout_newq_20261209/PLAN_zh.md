# heldout_newq_20261209：题目不同的 heldout（DAPO 新题 + 评测集题目）

## 动机（用户 12-09）

现有 heldout repl64 与训练池**题目相同**（同 16 query，仅换轨迹，overlap=0），
只能证明"同题跨轨迹"的间接收益；"跨题目"的证据目前只有 teacher 域，但那里
同时换了生成器（teacher 采样）和分布，无法归因。本任务补上干净的两格：

| set | 题目 | 轨迹生成器 | 与训练的关系 |
|---|---|---|---|
| `dapo_newq` | **16 道新 DAPO 题**（排除训练 16 题的 prompt_index 与 source_index） | base 学生，vLLM，T=1.0/top_p=1.0/max 7168，每题 4 条 = 64 条 | 同分布（DAPO 训练题库）、换题换轨迹 |
| `evalset` | **aime24(30)+aime25(30)+amc23(40)=100 题** | 同上，每题 2 条 = 200 条 | 换题库（评测集）、换轨迹；prompt 模板与 eval_ckpt_bench 同（enable_thinking=False） |

对照关系（评测矩阵现在补全为）：

- pool = 同题同轨迹（训练位 / 补集）；
- heldout repl64 = 同题换轨迹（已有）；
- **heldout dapo_newq = 同分布换题换轨迹（新）**；
- **heldout evalset = 换题库换轨迹（新，学生生成）**；
- teacher 域 = 换题换生成器换分布（已有）。

读数 = `eval_holdout_position_kl.py` 逐位 full-vocab RKL/FKL（npz 含
base 的 hs/ht/ps1/pt1/top1match 特征，可按教师熵分层），与既有臂数字
同口径可直接比。

## 已完成（本机 CPU 可完成部分）

- `select_new_questions.py` 已跑：`questions_newq.json`
  （prompt_index [4,34,39,40,46,54,62,78,90,93,100,104,108,112,115,123]，
  source_index 与训练 16 题零交集）、`questions_evalset.json`（100 题）。
- prompt 模板已抽查：dapo_newq 复用训练池 prompt_ids（逐位一致）；
  evalset 模板尾部 `…\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`，
  与 eval_ckpt_bench 的 enable_thinking=False 一致。

## 待执行（需要有卡镜像）

```bash
bash tasks/heldout_newq_20261209/run_gen_eval.sh          # 全流程
STAGE=gen bash tasks/heldout_newq_20261209/run_gen_eval.sh  # 只生成
```

幂等：已存在的 jsonl/npz 跳过；完成标志 GEN_DONE / EVAL_DONE / QUEUE_DONE，
失败留 FAIL_EVAL_* 标记不关机。

### 跨镜像路径切换（用户 12-09 要求）

所有路径可用环境变量覆盖，缺省值是本机（autodl 当前镜像）：

| 变量 | 缺省（本机） | Colab | 其他镜像 |
|---|---|---|---|
| `BASE_MODEL` | /root/autodl-tmp/models/models/Qwen3-1.7B | /content/models/Qwen3-1.7B | 按镜像实际路径 |
| `TEACHER_PATH` | /root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 | /content/models/Qwen3-4B-Instruct-2507 | 同上 |
| `DAPO_PARQUET` | /root/autodl-tmp/models/datasets/grpo_processed/train_opd_5120.parquet | /content/data/grpo_processed/… | 同上 |
| `EVAL_DATA_DIR` | /root/autodl-tmp/models/datasets/eval_processed/boxed | /content/data/eval_processed/boxed | 同上 |
| `PROMPTS_PKL` | outputs/teacher_state_traj_20261109/prompts.pkl | 随 repo clone | 随 repo |

**ARMS（待评臂）按镜像切换**——本镜像现存权重只有 4 个，默认 ARMS：

```
dynmixed=outputs/dynmixed_20261208/dynmixed/train/step_0200
dynmixed_rev=outputs/dynmixed_20261208/dynmixed_rev/train/step_0200
zc_rkl600=outputs/zeroconf_20261206/zeroconf_rkl/train_ext/run1/step_0600
zc_fkl600=outputs/zeroconf_20261206/zeroconf_fkl/train_ext/run1/step_0600
```

其余臂（joint4 8 臂、bal_quad 8 臂、mixed 10 臂、mass 4 臂、bb3600/fkl_arms、
fkl_allpos 等）权重在本镜像只剩 config/tokenizer（safetensors 已删，有备份）。
**在有备份的镜像上**示例：

```bash
ARMS="hl_rkl=outputs/bal_joint4_20261129/hl_rkl/train/step_0200 \
hl_fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
lh_rkl=outputs/bal_joint4_20261129/lh_rkl/train/step_0200 \
lh_fkl=outputs/bal_joint4_20261129/lh_fkl/train/step_0200 \
hh_rkl=outputs/bal_joint4_20261129/hh_rkl/train/step_0200 \
hh_fkl=outputs/bal_joint4_20261129/hh_fkl/train/step_0200 \
ll_rkl=outputs/bal_joint4_20261129/ll_rkl/train/step_0200 \
ll_fkl=outputs/bal_joint4_20261129/ll_fkl/train/step_0200" \
  bash tasks/heldout_newq_20261209/run_gen_eval.sh
```

生成产物（两个 jsonl）与题目文件随 repo 走，换镜像只需重评不重生成；
缺 checkpoint 的臂自动 SKIP 并打日志，不阻塞其他臂。

## 判读预案

- `dapo_newq` 降幅 ≈ heldout repl64 ⇒ 间接收益主要是"分布级"的，
  与题目身份无关；<< repl64 ⇒ 有相当成分是同题轨迹间共享
  （逐题风格/内容记忆），"跨题"收益要下修。
- `evalset` 降幅 < dapo_newq 且跷跷板方向与 teacher 域一致 ⇒
  收益衰减主要由"题库/分布移动"承载；≈ dapo_newq ⇒ 衰减主要来自
  生成器/长度差异。
- 两集合分别按 ht / top1match 分层：若新题上 FKL 臂的 RKL 伤害仍集中在
  教师低熵段（与 12-07 shortstep 一致），则"伤害由方向×教师低熵承载、
  与题目身份无关"闭合。

## 边界

- 学生生成 = base 学生（与训练池同协议），非训练后学生；
- evalset 每题 2 条（rollout 数少于 dapo_newq 的每题 4 条，长度方差大，
  AIME 平均长度高，逐题样本量小，分析时按 bench 分层读）；
- 单 seed（20261209），同一批轨迹对两臂评测（与既有协议一致）；
- 本镜像无卡，生成/评测需切有卡镜像执行。
