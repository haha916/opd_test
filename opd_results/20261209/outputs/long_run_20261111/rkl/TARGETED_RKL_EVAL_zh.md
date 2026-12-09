# 定向 RKL + 评测实验记录（2026-11-12）

> **2026-11-12 更新：64 条轨迹版本已完成收集。**
> `outputs/long_run_20261112/rkl/` 的 all-RKL 500 步已完成（64 条轨迹、每 8 步记录）。
> 用同一现象定义重新收集的位置数：
> **strict 1,180 / medium 2,898 / loose 3,916**（top1 正确子集分别为 129 / 200 / 451）。
> 文件：`outputs/long_run_20261112/rkl/flatten_positions_64traj.npz` 和 `.json`。
> **按用户要求排除初始 top1 正确的子集**（学生自己的高概率 token 必须不是教师 top1）：
> `strict_wrongtop1` 1,051 / `medium_wrongtop1` 2,698 / `loose_wrongtop1` 3,465；
> 文件 `outputs/long_run_20261112/rkl/flatten_positions_64traj_wrongtop1.json`。
> 主集合中初始 top1 正确的比例分别为 10.9% / 6.9% / 11.5%（非平凡位置整体是 66.3%）。
> 下面 8 条轨迹的 148/400/543 只是已被取代的预览，保留作历史记录。

## 要验证的假说（按用户原意记录）

- 这里的“模型性能”指**评测集上的表现**，不是 RKL/FKL/熵等训练指标。
- 现象：学生无法学会教师的高概率 token，反而去压低学生自己的高概率 token、
  提高“较高概率”的 token；这种位置可能不会提升、反而会损害模型性能。
- 该现象在 RKL 中也有，在 FKL 中更常见。
- 计划实验：从 RKL 运行中收集符合上述现象的位置 → **只在这些位置做 RKL**
  → 评测训练后的模型。

## 已收集的位置（all-RKL 500 步运行，前 8 条轨迹）

来源：`outputs/long_run_20261111/rkl/step_0001.npz`、`step_0500.npz`，
并集近似 RKL。操作化定义：

- A. 教师 top1 自信：`p_T(top1) >= pT1_min`
- B. 教师 top1 没学会：`p_S(top1, step500) < ratio * p_T(top1)`
- C. 学生初始 top1 被压低：`p_S(初始学生top1, step500) < p_S(初始学生top1, step1)`
  （strict 要求相对降幅 ≥10%）
- D. “较高概率”token 质量上升：初始 `p_S ∈ [mid_lo, mid_hi)` 的 token
  总质量在 step500 上升。

三个档位（阈值见下），并额外记录“初始学生 top1 是否就是教师 top1”的子集：

| 档位 | 条件 | 位置数 | 其中初始 top1 正确 | 初始 top1 错误 |
|---|---|---|---|---|
| strict | pT1≥0.5，初始学生 top1≥0.3，top1 相对降幅≥10%，step500 教师 top1<0.5·pT1，mid=[1%,20%] 上升 | **148** | 17 | 131 |
| medium | pT1≥0.3，初始学生 top1≥0.2，top1 下降，step500 教师 top1<0.5·pT1，mid=[0.1%,20%] 上升 | **400** | 23 | 377 |
| loose | pT1≥0.3，初始学生 top1≥0.1，top1 下降，step500 教师 top1<0.7·pT1，mid=[0.1%,20%] 上升 | **543** | 63 | 480 |

每条轨迹的 strict 数量：traj 0: 55，1: 20，2: 8，3: 3，4: 12，5: 19，6: 6，7: 25。

文件：

- `outputs/long_run_20261111/rkl/flatten_positions.npz`：全部 10,132 个位置的
  逐位置表（`traj, pos, rkl_a/b, rel_rkl_drop, pT1, s_t1_a/b, s_top1_a/b,
  rel_drop_top1, mid_*_01_20, mid_*_1_20, dmid_*, ps_r2_5_*, ps_r6_10_*,
  top1_was_correct, strict, medium, loose`）。
- `flatten_positions.json`：定义、统计和 `{traj, pos}` 列表
  （strict / medium / loose，以及各自的 `top1_correct` 子集）。
- 生成脚本：`scripts/analysis/collect_rkl_flatten_positions.py`。

注意：这些位置只是**前 8/64 条轨迹的预览**，且现象是在 all-RKL 500 步的学生
状态上诊断的；全量 64 条轨迹需要重放（见下）。

### 为什么只记录了 8 条（而不是之前用过的 32 条）

- 固定池共有 **64 条**轨迹，训练每一步都用全部 64 条（batch_size=64）；
  `--record-n` 只决定保存多少条轨迹的逐位置 top-60 记录。
- 长跑 5 臂启动时磁盘只剩约 19–22GB：每臂 500 步 × 32 条约需 7.2GB，
  5 臂约 36GB，放不下；所以用了 `--record-n 8`（每臂约 1.8GB）。
  见 `outputs/long_run_20261111/README.md`。
- 之前的 50 步实验确实记录过 32 条；但 500 步这 5 臂只保存了 8 条，而且没有
  模型权重，事后无法补出另外 24 条。
- 定向实验本来就要重放 all-RKL 以取得 step500 权重；重放时把 `--record-n`
  设为 32（或直接对全部 64 条在线计算标记），并且只保存 step1/step500 的
  逐位置统计或掩码、不保存全部 500 步记录，就不会有磁盘问题。这样能得到
  32（或 64）条轨迹的完整位置集合。

## 后续实验方案（尚未运行）

### 前提

all-RKL 500 步这一臂**没有保存模型权重**（`weights_saved: false`），所以不能
直接从 step500 的学生继续。现有可用的训练后模型只有：

```
outputs/Qwen3-1.7B-nothink-OPD-sample_reverse_kl-teacher-Qwen3-4B-Instruct-2507-lr1e-6-bs64-steps80/global_step_80
```

### 方案 A：重放 all-RKL，得到全 64 条轨迹的掩码，再从 step500 继续

1. 用相同配置/种子重放 all-RKL 500 步，先核对 `metrics.jsonl` 与现有日志一致；
   保存 step500 学生权重，并保存 step1/step500 全部 64 条轨迹的逐位置
   RKL、教师/学生 top1、mid 质量等量。
2. 在全部 64 条轨迹上按同一 strict/medium/loose 定义重建掩码
   （预计位置数约为本次的 8 倍量级）。
3. 从 step500 权重出发，只对掩码位置做 RKL，训练 N 步（建议 100–300），
   保存每个 checkpoint（HF/bf16）。
4. 评测 + 对照（见下）。

### 方案 B：从现有 OPD step80 checkpoint 出发（更省，先测“额外一次定向 RKL”）

1. 先评测 step80 checkpoint 作为 baseline。
2. 在该 checkpoint 上对 64 条固定轨迹重新诊断同一现象（需要一次前向统计），
   或直接使用本次收集的 step500 掩码（口径不完全一致）。
3. 只对掩码位置做 RKL 若干步，保存 checkpoint，按同一评测配置评测。

### 方案 C：直接用本次 8 条轨迹的位置（最省）

- 只在 8 条轨迹的 strict/medium/loose 位置上做 RKL；模型变化可能较小，
  评测差异也可能较小。

### 对照

- 同数量、同初始 KL 分层的随机位置做 RKL；
- 只对补集位置做 RKL；
- 继续全位置 RKL（相同额外步数）；
- 可选：同一位置集合改用 FKL，直接比较两种损失。

### 评测

- `scripts/eval/eval_math.sh`：默认
  `math500 aime24 aime25 amc23 minerva olympiadbench`，val_n=16。
- 或 `scripts/eval/run_ckpt_curve.sh`：`aime24 aime25 amc23`，n=4，
  max_tokens=32768，temperature=0.6，top_p=0.95，`ENABLE_THINKING=False`。
- **必须使用 base tokenizer**：`--tokenizer-path
  /root/autodl-tmp/models/models/Qwen3-1.7B`（run_ckpt_curve.sh 已带该参数）。
- 评测前确认 checkpoint 是 BF16 HF 格式（`scripts/opd/bf16_ckpt.py`）。
- baseline 和定向训练后的模型用完全相同的评测配置/采样数，报告各 benchmark
  的 pass@1 和平均分。

## 当前状态

5 臂长跑队列仍在运行（jsd → dynamic_fkl → dynamic_jsd），结束后自动关机；
本实验需在重启后安排。本次只做了位置收集和方案记录，没有启动新训练。
