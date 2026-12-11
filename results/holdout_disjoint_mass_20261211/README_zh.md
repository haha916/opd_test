# 换题 heldout 重评（修正 query 污染）——mass_select 三臂 + sumrf，2026-12-11

旧 held-out 集（`selected_repl_64.json`，repl64）与固定池训练**共用同 16 个 query**
（query 级重叠 16/16，只是轨迹重采），违反「held-out = 不同题目」的评测协议，实测使
KL 降幅虚高。本实验在**两套 prompt 级不相交的干净 heldout** 上重评本镜像现存的
step_0200 权重，并给出新旧对照。

本镜像 `outputs/` 下只有 4 个本地臂还留有完整权重（其余历史 run 权重已清，仅存
config/tokenizer；bal_joint4 / bal_quad 八臂的干净重评由另一镜像完成，见 opd_test
`results/heldout_bench_20261209/`）：

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | **Qwen3-1.7B** | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照，全词表重算，无缓存） | **Qwen3-4B-Instruct-2507** | `/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507` |
| 被评 ① | `mass_select_20261205/mass_hi_rkl/train/step_0200` | 高冲突质量选位 + RKL |
| 被评 ② | `mass_select_20261205/mass_hi_fkl/train/step_0200` | 高质量选位 + FKL |
| 被评 ③ | `mass_select_20261205/mass_lo_fkl/train/step_0200` | 低质量选位 + FKL |
| 被评 ④ | `traj_run_sumrf_20261204/train/step_0200` | sum_rkl_fkl 同配置同种子复训 |
| （参照） | mass_lo_rkl / sum_rkl_fkl 原件 | 权重已删，只有旧口径数字 |

`mass_lo_rkl`（旧口径行）与 `sumrf`（旧口径取 `mixed_loss_3arm_20261202` 的
`sum_rkl_fkl` 原件数字）的对照均标注了非同一权重的口径限制。

## 数据口径（两套 prompt 级不相交 heldout，题目均未参与训练）

1. **restdisjoint16**（in-distribution）：`train_rest.parquet`（OPD-5120 split 的
   补集，12,271 题）seed 0 抽 16 题，对 OPD-5120 全量做 prompt-key 禁用（5,110 个
   ban key）；× 每题 4 条 base rollout = **64 traj / 103,774 pos**，零截断。
2. **bench-student**（off-distribution）：aime24 + aime25 + amc23 全 100 题 × 每题
   4 条 base rollout = **400 traj / 759,486 pos**（aime24 285,737 / aime25 259,047 /
   amc23 214,702）。

**采样协议与训练池一致**：base 学生 vLLM 采样，T=1.0、top_p=1.0、top_k=-1、max
7168 tokens、stop `<|im_end|>`/`<|endoftext|>`；prompt 用 base tokenizer
`enable_thinking=False`（nothink）编码。teacher logp 由 eval 脚本逐段全词表重算。

**干净性自检（全过）**：

- restdisjoint16 与 OPD-5120（5,120 行）user-content 重叠 **0**；与训练 16 题
  重叠 **0**；与 train_rest 自身的重叠 16/16（它就抽自 train_rest，训练 16 题在
  OPD-5120 内，被 ban 自动排除）。
- rest↔opd 有 58 条 user-content 重复题，prompt-key ban **58/58 全部拦下**。
- 旧 eval 产物一律不删不覆盖：新文件全部用新名字（`holdout_restdisjoint*`、
  `bench_student*`），`holdout_repl64.json` 原样保留。
- base 绝对 KL：restdisjoint16 RKL 0.3989 / FKL 0.4712，repl64 0.3560 / 0.4359
  ——接近（分布偏移不是主因，虚高才是）。
- 显存：teacher(4B)+5×1.7B ≈ 26GB，单进程跑完（32GB 卡）。

## 主结果（正 = 比 base 更接近 teacher；新结论一律以干净集为准）

| arm | ΔRKL (rest) | ΔFKL (rest) | ΔJSD (rest) | ΔRKL (bench) | ΔFKL (bench) | （repl64 旧口径 ΔRKL / ΔFKL） |
|---|---:|---:|---:|---:|---:|---|
| mass_hi_rkl | +23.4% | +24.1% | +16.8% | +24.8% | +24.7% | +30.7 / +33.6 |
| mass_hi_fkl | +19.0% | +39.4% | +19.7% | +20.8% | +39.5% | +26.7 / +47.3 |
| mass_lo_fkl | +20.1% | +37.5% | +19.6% | +22.6% | +37.5% | +28.4 / +46.7 |
| sumrf | +20.8% | +32.3% | +18.3% | +22.6% | +31.4% | +27.9 / +39.9（原件） |

base 聚合：restdisjoint16 RKL 0.3989 / FKL 0.4712 / JSD 0.0585；bench-student
RKL 0.4123 / FKL 0.4863 / JSD 0.0618；repl64（旧）0.3560 / 0.4359 / 0.0524。

**逐 bench**（bench-student npz 按 traj 边界推导，aime24 / aime25 / amc23 的
ΔRKL / ΔFKL）：mass_hi_fkl +22.4/+40.7、+20.0/+38.3、+19.7/+39.2；mass_hi_rkl
+26.2/+26.3、+24.4/+24.2、+23.6/+23.2；mass_lo_fkl +23.7/+39.0、+22.2/+36.3、
+21.5/+37.0；sumrf +23.9/+32.7、+22.3/+30.6、+21.0/+30.7。三个 bench 内互差
≤3pp。详见 `eval/bench_student_bybench.md`。

**结论（大白话）**：

1. **方向全部保持**：换到没见过题的两套 heldout，四个模型的 RKL/FKL 改进方向与
   污染口径一致，没有出现翻负（本镜像这批臂 FKL 全正）。
2. **量级收缩**：干净口径约为旧口径的 72–83%；RKL 臂的 FKL 收缩最明显
   （mass_hi_rkl FKL +33.6%→+24.1%）。
3. **两套干净集互差 ≤2.5pp**（判据 ≤3pp），逐 bench 亦一致 → 数字稳健。
4. **分象限**（阈值 1 nat，base hs×ht 定象限；LL 占 83–84% 质量，聚合数字由 LL
   主导，勿用 per-position 比值）：FKL 臂在 **LH 象限**涨幅最大（+54~57%，
   跟随教师高熵铺开）；mass_hi_rkl 在 **HL 象限**最强（+34~35%）。两套集的
   象限表几乎一致。
5. **熵签名**（干净集上复现参考镜像的三分类）：mass_hi_rkl 收缩（HL −0.36~−0.38
   nats、HH −0.21）；mass_{hi,lo}_fkl 在 LH 扩张（+0.45~+0.49 nats）；sumrf 轻微
   双向（LH +0.33~+0.37）。本镜像没有 LH 系纯 FKL 臂，扩张由 mass FKL 两臂与
   sumrf 体现。
6. **sumrf 复训快照**（restdisjoint16，step 50/100/150/200）：FKL 降幅前 50 步
   已基本到位（+39.8%），此后缓慢回落到 +32.3%；RKL 从 +16.3% 爬到 +21~23% 后
   平台——sum loss 先吃下 FKL 侧、再逐渐补 RKL 侧。

## 口径提醒

- bench 题分布 ≠ DAPO：量级差异含分布效应；两干净集 base 绝对 KL 与 repl64 接近
  （RKL 0.399 / 0.412 vs 0.356），分布偏移不是主因，query 污染虚高才是。
- repl64 旧口径数字只作历史对照，不覆盖、不删除；引用旧降幅的结论一律以本表的
  干净口径为准。
- sumrf 的旧对照数字来自 mixed_loss_3arm 的原件；traj_run_sumrf 是同配置同种子
  复训（非同一权重），跨行对照有复训噪声。
- eval 脚本输出的 `overlap_with_training_selected_64: 0` 是脚本遗留字段，真实
  干净性以上述自检为准。

## 与 mixed3arm 干净重评互证（跨镜像复现）

opd_test `results/heldout_bench_mixed3arm_20261210/`（另一镜像，原件权重）给出
`sum_rkl_fkl` 原件的干净口径：restdisjoint16 **+21.5 / +33.0**、bench-student
**+22.7 / +31.6**、bench-pool +14.4 / +25.2（RKL / FKL）。与本镜像 sumrf 复训
（+20.8 / +32.3 与 +22.6 / +31.4）互差 **≤0.7pp**（restdisjoint）/ ≤0.2pp
（bench-student）：

- 复训忠实于原件（同配置同种子复现出同水平的泛化）。
- 两个镜像独立建 heldout、独立评测，结果一致 → 干净口径协议可复现。
- bench-pool（评测集 16 题 × 64 rollout 口径）量级低于学生轨迹两套，与「量级
  差异含分布效应」的提醒一致。

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
DATA=/root/autodl-tmp/models/datasets/grpo_processed

# 1. restdisjoint16 题集（seed 0，ban OPD-5120）
$PY -I $REPO/scripts/analysis/build_holdout_queries.py \
  --rest-parquet $DATA/train_rest.parquet --opd-parquet $DATA/train_opd_5120.parquet \
  --tokenizer-path /root/autodl-tmp/models/models/Qwen3-1.7B \
  --n 16 --seed 0 --out $REPO/outputs/holdout_restdisjoint_20261209/queries.json

# 2. base rollouts（训练采样协议）
$PY -I $REPO/scripts/analysis/collect_holdout_rollouts.py \
  --queries-json $REPO/outputs/holdout_restdisjoint_20261209/queries.json \
  --n-samples 4 --out-dir $REPO/outputs/holdout_restdisjoint_20261209
#    bench：--parquet $DATA/val_{aime24,aime25,amc23}.parquet --n-queries 30/30/40

# 3. 聚合 RKL/FKL/JSD（teacher+base+4 臂单进程）
$PY -I $REPO/scripts/analysis/eval_holdout_kl.py \
  --data ...rollouts.jsonl --selected ...selected_64.json \
  --models base=$BASE mass_hi_rkl=... mass_hi_fkl=... mass_lo_fkl=... sumrf=... \
  --device cuda --chunk 64 --out <eval>/holdout_restdisjoint.json

# 4. 逐位置 npz + 分象限表
$PY -I $REPO/scripts/analysis/eval_holdout_position_kl.py ... --out <eval>/*.npz
$PY -I $REPO/scripts/analysis/analyze_holdout_quadrant_arms.py \
  --npz restdisjoint=<eval>/holdout_restdisjoint_position_kl.npz \
       benchstudent=<eval>/bench_student_position_kl.npz \
  --arms mass_hi_rkl=rkl mass_hi_fkl=fkl mass_lo_fkl=fkl sumrf=sum \
  --out <eval>/holdout_quadrant_summary.md
```

## 文件清单

- `eval/holdout_disjoint_summary.md` — 新旧对照总表（生成脚本
  `scripts/analysis/summarize_holdout_mass_20261211.py`）
- `eval/holdout_quadrant_summary.md|.json` — 分象限 RKL/FKL/熵表
  （`analyze_holdout_quadrant_arms.py`）
- `eval/bench_student_bybench.md|.json` — bench 内分数据集表
  （`bybench_from_npz.py`，traj 边界 aime24 0–119 / aime25 120–239 / amc23 240–399）
- `eval/*.json` — 聚合评测原始输出；`eval/*.npz` — 逐位置 dump（restdisjoint
  103,774 pos；bench 759,486 pos，含每模型 rkl/fkl/hs + base ht 等）
- `data/restdisjoint16/` — queries + rollouts + selected；`data/bench_student/`
  — 各 bench queries + 汇总 selected（rollouts 太大不入库，按 §复现重采）
