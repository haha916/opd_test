# 换题 heldout 重评（修正 query 污染）——dynmixed 正反两臂，2026-12-11

旧 held-out 集（`selected_repl_64.json`，repl64）与固定池训练**共用同 16 个 query**
（query 级重叠 16/16，只是轨迹重采），违反「held-out = 不同题目」的评测协议，实测使
KL 降幅虚高。本实验在**三套 prompt 级不相交的干净 heldout** 上重评本镜像现存、且
opd_test 上尚无干净重评的最后两个权重：dynmixed / dynmixed_rev（step_0200）。

opd_test 上已有的干净重评按任务要求**全部跳过**（不再重跑）：

| 已覆盖 | 位置 |
|---|---|
| joint4 八臂 | 分支 `heldout-disjoint-20261209`（TASKS.md 12-09 节） |
| bal_quad 八臂 | 分支 `bench-heldout-20261209`（results/heldout_bench_20261209） |
| fkldom 四臂 | main `results/fkldom_restdisjoint_20261210` + `results/heldout_bench_fkldom_20261210` |
| mixed3arm 六臂 | main `results/mixed3arm_restdisjoint_20261210` + `results/heldout_bench_mixed3arm_20261210` |
| entropy7 / mass 三臂+sumrf | main `results/holdout_disjoint_entropy7_20261211` / `results/holdout_disjoint_mass_20261211` |
| zeroconf ext 两臂 + sumrf 锚 | main `results/holdout_disjoint_zeroconf_20261211` |

全部分支（main / results-20261209 / heldout-disjoint / bench-heldout / dstok-refresh）
文件树核对过：dynmixed 两臂在 git 上零命中，是全系列仅剩未覆盖的权重。

## 实验模型

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（bench/pool 轨迹生成 + 对照） | **Qwen3-1.7B** | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照，eval 脚本全词表重算，无缓存） | **Qwen3-4B-Instruct-2507** | `/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507` |
| 被评 ① | `dynmixed_20261208/dynmixed/train/step_0200` | 动态重位→FKL、其余→RKL（200 步） |
| 被评 ② | `dynmixed_20261208/dynmixed_rev/train/step_0200` | 反向对照：重位→RKL、其余→FKL |

## 数据口径（三套 prompt 级不相交 heldout，题目均未参与训练）

1. **restdisjoint16**（in-distribution）：与 mass/zeroconf 重评**逐字节同一份**
   （queries + base rollouts + selected_64 取自 opd_test
   `results/holdout_disjoint_mass_20261211/data/restdisjoint16/`，16 题 seed 0 抽自
   `train_rest.parquet`、对 OPD-5120 全量 prompt-key ban）
   = 64 traj / 103,774 pos（4/题，零截断，均长 1,621 token）。
2. **bench-student**（off-distribution）：aime24/aime25/amc23 全 100 题（30/30/40），
   base 学生本地重采 4 条/题（与 mass/zeroconf 重评同一题集），T=1.0 / top_p=1.0 /
   max 7168 / stop `<|im_end|>`/`<|endoftext|>`、nothink 编码
   = 400 traj / 769,027 pos（仅 1 条截断）。
3. **bench-pool**（评测集口径）：与全系列同一份 16 题（math500×8、aime24×2、
   aime25×2、amc23×2、minerva×2，queries.json blob `0beedc8` 五镜像一致；剥公共
   指令样板后对 DAPO-Math-17k 全量 17,391 题 dedup 零重叠），本地重建 64 rollouts/题
   → teacher logp → seed 0 选 4/题 = 64 traj / 70,382 pos。

prompt 一律 base tokenizer `enable_thinking=False`（与 20261109 训练池模板逐位一致，
尾部 `<|im_start|>assistant\n<think>\n\n</think>\n\n`）。teacher logp 由 eval 脚本
逐段全词表重算，不使用任何缓存。

**干净性自检**（`scripts/analysis/selfcheck_clean_20261211.py`，4/4 全过）：

- restdisjoint16 vs OPD-5120（5,008 个唯一 ban key）重叠 **0/16**；
  vs 训练 16 题（prompt_ids 精确匹配 + 解码 user 文本双口径）重叠 **0/16**。
- bench 三套题来自外部评测集 parquet，与 DAPO 训练题库不同源。
- bench-pool 16 题 vs DAPO（train_opd_5120 + DAPO-Math-17k 全量共 22,511 参照）
  文本 dedup 重叠 **0**。
- 提醒：`query` / `source_index` 是**编号不是文本**，跨资产比对题目必须用
  `prompt_ids` 或解码后的 user 文本，否则会出现「16/16 重叠」的编号撞号假阳性。
- 旧 eval 产物一律不删不覆盖：新文件在 `results/heldout_clean_20261211/`、
  `outputs/holdout_restdisjoint_20261211/`（git 共享资产的本地副本）、
  `outputs/holdout_bench_student_20261211/`、`outputs/heldout_bench_20261211/`。

## 主结果（正 = 比 base 更接近 teacher；结论一律以干净集为准）

| arm | ΔRKL rest | ΔFKL rest | ΔJSD rest | ΔRKL bench | ΔFKL bench | ΔRKL pool | ΔFKL pool | 旧 repl64 ΔRKL / ΔFKL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynmixed | **+28.6%** | **+29.4%** | +21.8% | +29.5% | +29.0% | +24.4% | +22.1% | +45.3 / +44.9 |
| dynmixed_rev | +22.9% | **+48.5%** | +25.0% | +24.1% | +47.8% | +18.7% | +44.4% | +40.0 / +60.7 |

base 绝对：restdisjoint16 RKL 0.3989 / FKL 0.4719 / JSD 0.0586（与 mass 重评的
0.3989 逐位一致——同一份轨迹；FKL 差 7e-4 属 bf16 跨卡数值噪声）；bench-student
RKL 0.4152 / FKL 0.4900；bench-pool RKL 0.3932 / FKL 0.4379；旧 repl64
0.3560 / 0.4359。base 绝对量级接近（0.39–0.42 vs 0.356），分布偏移不是主因，
query 污染虚高才是。

**两套学生轨迹干净集互差 ≤1.2pp**（判据 ≤3pp），方向逐格一致 → 数字稳健。
bench-pool 比学生轨迹两套低 4–6pp——评测集 16 题分布 ≠ DAPO，量级差异含分布
效应，与 fkldom/mixed3arm/mass/zeroconf 重评格局一致。

**干净/污染量级比**（同权重旧行）：dynmixed RKL 0.63×、FKL 0.65×；dynmixed_rev
RKL 0.57×、FKL 0.80×——比 zeroconf（0.73–0.84×）、mass（0.72–0.83×）收缩更多，
符合预期：两臂在**全池** 86,803 位上训练（zc/mass 只训 1,400 位选位子集），
对 16 个训练 query 的针对性记忆占比更大，污染虚高也更厚。

**逐 bench**（bench-student，ΔRKL / ΔFKL，main 版 `eval_teacher_eval_kl.py`
复跑；其聚合与本地版 `eval_bench_student_kl.py` 逐格一致 ≤0.1pp，双实现互证）：

| arm | aime24 | aime25 | amc23 |
|---|---|---|---|
| dynmixed | +30.4 / +30.3 | +29.5 / +29.0 | +28.5 / +27.2 |
| dynmixed_rev | +25.2 / +48.8 | +23.7 / +46.3 | +23.2 / +48.3 |

逐 bench 互差 ≤2.1pp，方向逐格一致；aime24 略高、amc23 略低（与 zc/mass 重评
的逐 bench 格局相同）。

## 分象限（阈值 1 nat，base hs×ht 定象限；LL 占 87.5% 质量，聚合数字由 LL 主导，
勿用 per-position 比值；%red 为池化口径；详见 `QUADRANTS_zh.md`）

- **dynmixed_rev 的 FKL 在 LH 象限最强**：LH FKL 池化 +61.1%（LL +41.7%、
  HH +36.9%），跟随教师高熵铺开分布；RKL 在 LH 也 +33.3%——其余位→FKL 占
  96.9% 位置，行为接近全池 FKL 臂（zc_fkl LH +51.8~54.0 同格局）。
- **dynmixed 象限全正、无翻负**：RKL 最强在 HL +31.6%（LH +28.6、HH +27.3、
  LL +20.0），LH FKL +41.9%；聚合 FKL +22.1% 全象限为正——12-08 旧口径
  「教师域无 FKL 伤害」的结论在干净集上保持（对比：joint4 系 hl_rkl/ll_rkl
  的聚合 FKL 换题后翻负）。重位→FKL、其余→RKL 的混合分配避免了全局锐化。
- 熵签名（ΔH_S = 臂 − base，nats）：dynmixed 两向混合——HL 收缩 −0.34、
  LH 扩张 +0.26、HH −0.11、LL −0.01（RKL/FKL 各盖一半位置，熵效应相抵，总体近零）；
  dynmixed_rev 是 FKL 系扩张签名——LH +0.57、HH +0.25（与 zc_fkl LH +0.42
  同型、幅度更大），非坍缩。

## 结论（大白话）

1. **方向全部保持，无翻负**：换到没见过题的三套 heldout，两臂 RKL/FKL 改进方向
   与污染口径一致；12-08 的两臂定性结论（dynmixed 综合最优、无 FKL 伤害；
   dynmixed_rev ≈ 全 FKL）在干净集上成立。
2. **量级收缩 0.57–0.80×**：dynmixed RKL +45.3→+28.6、FKL +44.9→+29.4；
   dynmixed_rev RKL +40.0→+22.9、FKL +60.7→+48.5。全池训练臂的虚高比
   选位训练臂（zc/mass，0.72–0.84×）更厚。
3. **数字稳健**：两套干净集互差 ≤1.2pp、bench-pool 低 4–6pp 但格局不变。
4. **dynmixed 的 FKL 优势在干净集上仍显著**：FKL +29.4 对 RKL 主导臂常见
   +20 出头（zc_rkl +24.5、mass_hi_rkl +24.1），RKL +28.6 也高于全 RKL 臂
   （+21~23）——「重位 FKL + 其余 RKL」的动态分配在换题后仍是本系列里
   两指标同时最强的 RKL/FKL 混合臂。

## 口径提醒

- bench 题分布 ≠ DAPO：三套集的量级差异含分布效应；跨实验比较请用同一套口径。
- repl64 旧口径数字只作历史对照，不覆盖、不删除；凡引用旧降幅的结论一律以
  干净口径为准。
- restdisjoint16 与 mass/zeroconf 共享同一份轨迹 → dynmixed 两臂数字与
  mass/zeroconf README 的同表数字可直接逐格比较；bench/pool 是本地重采，
  与其他镜像同口径但不同轨迹，比较到表格精度即可。

## 文件清单

| 文件 | 内容 |
|---|---|
| `README_zh.md` | 本文件 |
| `OLD_VS_NEW_zh.md` | 新旧对照表（`summarize_holdout_disjoint_dynmixed.py` 产物） |
| `QUADRANTS_zh.md` / `.json` | bench-pool 象限分层全表（ΔRKL/ΔFKL/%red/ΔH_S） |
| `eval/holdout_restdisjoint.json` | 协议 1 聚合（base+两臂） |
| `eval/bench_student_kl.json` | 协议 2 聚合（本地版 eval_teacher_eval_kl 脚本） |
| `eval/bench_student_kl_bybench.json` | 协议 2 聚合+逐 bench（main 版脚本，与系列同口径） |
| `eval/group_1_dynmixed_dynmixed_rev.json` | 协议 3 聚合（bench-pool） |
| `eval/positions_g1.npz` | 逐位置 traj/pos/ht + 3 模型 × rkl/fkl/hs（70,382 行） |
| `data/restdisjoint16/` | 共享资产副本：queries.json / selected_64.json（rollouts 见 mass 结果目录） |
| `data/bench_student/<bench>/queries.json` | bench 题清单（rollouts 可按复现命令重采） |
| `data/benchpool/` | pool queries.json + heldout_selected_64.json |

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
# restdisjoint16 复用 git 资产（本目录 data/ 下有 queries+selected 副本）；
# bench/pool rollouts 本地重采 + 三套聚合评测 + 象限表 + 对照表：
bash scripts/analysis/run_holdout_dynmixed_20261211.sh
# 干净性自检（4 项）：
$PY -I scripts/analysis/selfcheck_clean_20261211.py --pool-queries <pool>/queries.json
# 新旧对照表：
$PY -I scripts/analysis/summarize_holdout_disjoint_dynmixed.py \
  --res-dir results/holdout_disjoint_dynmixed_20261211 \
  --out results/holdout_disjoint_dynmixed_20261211/OLD_VS_NEW_zh.md
```

runner 幂等（逐产物复用守卫），`STAGE=collect|pool3|eval|pos3|quad|summary` 可单跑；
`ARMS="name=path ..."` 环境变量可切其他镜像的臂。
