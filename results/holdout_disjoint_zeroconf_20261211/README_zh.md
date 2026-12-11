# 换题 heldout 重评（修正 query 污染）——zeroconf ext 两臂 + sumrf 锚点，2026-12-11

旧 held-out 集（`selected_repl_64.json`，repl64）与固定池训练**共用同 16 个 query**
（query 级重叠 16/16，只是轨迹重采），违反「held-out = 不同题目」的评测协议，实测使
KL 降幅虚高。本实验在**三套 prompt 级不相交的干净 heldout** 上重评本镜像现存且
尚未被覆盖的 step_0600/step_0200 权重，并给出新旧对照。

opd_test 上已有的干净重评（fkldom 四臂、mixed3arm 六臂、mass 三臂 + sumrf、
joint4/bal_quad 八臂）按任务要求**全部跳过**；本镜像 `outputs/` 下还留有完整权重
且未覆盖的只剩 zeroconf ext 两臂：

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | **Qwen3-1.7B** | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照，全词表重算，无缓存） | **Qwen3-4B-Instruct-2507** | `/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507` |
| 被评 ① | `zeroconf_20261206/zeroconf_rkl/train_ext/run1/step_0600` | zero-conf 选位 + RKL，200→600 步延长训练 |
| 被评 ② | `zeroconf_20261206/zeroconf_fkl/train_ext/run1/step_0600` | zero-conf 选位 + FKL，200→600 步延长训练 |
| （锚点） | `traj_run_sumrf_20261204/train/step_0200` | 已被 mass 重评覆盖；本镜像复跑作跨镜像端到端校验 |

zeroconf 的 step_0200 权重已删（仅存 config/tokenizer），其旧 repl64 数字
（zc_rkl +26.6/+33.1、zc_fkl +24.8/+46.4，见 `zeroconf_20261206/eval/holdout_repl64.json`）
只作历史对照；**与本次被评权重相同的旧行是 ext s600 的 repl64 数字**
（zc_rkl +27.5/+33.7、zc_fkl +25.6/+44.5，见 `zeroconf_20261206/eval/ext/*_s600.summary.json`）。

## 数据口径（三套 prompt 级不相交 heldout，题目均未参与训练）

1. **restdisjoint16**（in-distribution）：与 mass 重评**逐字节同一份**
   （queries + base rollouts 取自 opd_test `results/holdout_disjoint_mass_20261211/data/`，
   16 题 seed 0 抽自 `train_rest.parquet`、对 OPD-5120 全量 ban）= 64 traj / 103,774 pos。
2. **bench-student**（off-distribution）：与 mass 重评同一题集（aime24/aime25/amc23
   30/30/40 题），base rollouts 本地重采，T=1.0、top_p=1.0、max 7168、stop
   `<|im_end|>`/`<|endoftext|>`，nothink 编码 = 400 traj / 779,290 pos。
3. **bench-pool**（评测集口径）：与全系列同一份 16 题（math500×8、aime24×2、
   aime25×2、amc23×2、minerva×2，queries.json blob `0beedc8` 三镜像一致），
   本地重建 64 rollouts/题 → teacher logp → 选 4/题 = 64 traj / 69,595 pos。

teacher logp 由 eval 脚本逐段全词表重算，不使用任何缓存。

**干净性自检（本次运行日志 `logs/selfcheck_cleanliness.log`，全过）**：

- restdisjoint16 与 OPD-5120（5,092 个唯一 user-content ban key）重叠 **0/16**；
  与训练 16 题（按 prompt_ids 精确匹配 + 解码 user 文本双重口径）重叠 **0/16**；
  rollouts 64 traj、零截断。
- bench 三套题来自外部评测集 parquet，与训练分布天然不相交；bench-pool 题集
  与 DAPO-Math-17k 全量 17,391 题 dedup 由建题脚本完成（零重叠）。
- 比对提醒：`queries.json` / 池行里的 `query`、`source_index` 字段是**编号不是
  文本**，跨资产比对题目必须用 `prompt_ids` 或解码后的 user 文本，否则会出现
  「16/16 重叠」这类编号撞号的假阳性。
- 旧 eval 产物一律不删不覆盖：全部新文件在 `outputs/holdout_zeroconf_20261211/`；
  `zeroconf_20261206/eval/*` 原样保留。
- eval 脚本输出的 `overlap_with_training_selected_64: 0` 是脚本遗留字段，真实
  干净性以上述自检为准。

## 主结果（正 = 比 base 更接近 teacher；新结论一律以干净集为准）

| arm | ΔRKL rest | ΔFKL rest | ΔJSD rest | ΔRKL bench | ΔFKL bench | ΔRKL pool | ΔFKL pool | 旧s600 ΔRKL/ΔFKL | 旧s200 ΔRKL/ΔFKL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zc_rkl_s600 | +21.4% | +24.5% | +15.8% | +22.7% | +24.9% | +17.5% | +19.1% | +27.5 / +33.7 | +26.6 / +33.1 |
| zc_fkl_s600 | +20.0% | +37.2% | +18.9% | +21.5% | +37.2% | +16.1% | +32.7% | +25.6 / +44.5 | +24.8 / +46.4 |
| sumrf（锚点） | +20.8% | +32.3% | +18.3% | +22.9% | +31.4% | +15.9% | +28.0% | — | +27.9 / +39.9（原件） |

base 绝对：restdisjoint16 RKL 0.3989 / FKL 0.4712 / JSD 0.0585（与 mass 重评
完全一致——同一份轨迹）；bench-student RKL 0.4191 / FKL 0.4917；bench-pool
RKL 0.3957 / FKL 0.4428；旧 repl64 0.3560 / 0.4359 / 0.0524。base 绝对量级
接近（0.40~0.42 vs 0.356），分布偏移不是主因，query 污染虚高才是。

**两套学生轨迹干净集互差 ≤2.1pp**（判据 ≤3pp）；逐 bench（aime24/aime25/amc23）
互差 ≤3.4pp，方向一致。bench-pool 比学生轨迹两套低 3~5pp——评测集 16 题分布
≠ DAPO，量级差异含分布效应，与 fkldom/mixed3arm/mass 重评的格局一致。

**干净/污染量级比**（同权重 s600 旧行）：zc_rkl RKL 0.78×、FKL 0.73×；zc_fkl
RKL 0.78×、FKL 0.84×——与 mass 重评的 72–83% 区间吻合。

**逐 bench**（bench-student，ΔRKL / ΔFKL）：

| arm | aime24 | aime25 | amc23 |
|---|---:|---:|---:|
| zc_rkl_s600 | +23.7 / +26.7 | +22.7 / +24.4 | +21.4 / +23.1 |
| zc_fkl_s600 | +22.6 / +38.6 | +21.4 / +36.2 | +20.3 / +36.6 |
| sumrf | +23.9 / +32.7 | +23.3 / +30.5 | +21.0 / +30.7 |

## 分象限（阈值 1 nat，base hs×ht 定象限；LL 占 82–86% 质量，聚合数字由 LL
主导，勿用 per-position 比值；%red 为池化口径）

- **FKL 臂在 LH 象限最强**：zc_fkl LH FKL +54.0/+53.9/+51.8（rest/bench/pool），
  跟随教师高熵铺开分布，与 mass FKL 臂（+54~57%）同格局。
- **zc_rkl 的 RKL 在 HL 象限最强**（+31.9/+32.6），LH +23~24，四象限全正。
- bench-pool 逐象限细节见 `eval/QUADRANTS_zh.md`（每臂 ΔRKL/ΔFKL/%red/ΔH_S 全列）；
  学生轨迹两套的象限表见 `eval/holdout_quadrant_summary.md`，两套几乎逐格一致。

## 熵签名（ΔH_S = 臂 − base，nats）

- **zc_fkl_s600：LH 扩张** +0.42~+0.43（三套一致），总体轻微 +0.04~+0.05——
  是「跟随教师铺开」而非坍缩，非 `hl_fkl` 异类模式。
- **zc_rkl_s600：HL 收缩** −0.29~−0.32、HH −0.14，总体仅 −0.01——比 joint4 系
  RKL 臂的坍缩签名（总体 ΔH_S −0.4~−0.6）温和得多；zero-conf 选位训出的臂
  没有全局锐化。
- **sumrf：LH +0.33~+0.37**，与 mass 重评的 sumrf 行逐格一致。

## 结论（大白话）

1. **方向全部保持**：换到没见过题的三套 heldout，两个 zeroconf 臂的 RKL/FKL
   改进方向与污染口径一致，没有出现翻负；600 步延长训练的增益大部分是真的。
2. **量级收缩 73–84%**：虚高部分剔除后，zc_rkl RKL +27.5→+21.4、FKL +33.7→+24.5；
   zc_fkl FKL +44.5→+37.2。
3. **数字稳健**：两套干净集互差 ≤2.1pp、逐 bench ≤3.4pp、bench-pool 低 3~5pp
   但格局不变。
4. **「zc_rkl 全象限零 FKL 伤害」在干净集上成立且更强**：bench-pool 象限表里
   zc_rkl 的 FKL 池化降幅四象限全正（+12.0~+37.6），不是零伤害而是处处正收益。
5. **跨镜像锚点通过**：sumrf 本镜像复跑与 mass 重评同表同值（rest +20.8/+32.3
   vs +20.8/+32.3；bench ≤0.3pp；象限与熵签名逐格一致）——两镜像独立重建
   bench/pool 轨迹、独立评测，干净口径协议可复现。

## 口径提醒

- bench 题分布 ≠ DAPO：三套集的量级差异含分布效应；跨实验比较请用同一套口径。
- repl64 旧口径数字只作历史对照，不覆盖、不删除；凡引用旧降幅的结论一律以
  本表的干净口径为准。
- zeroconf step_0200 权重已删，其干净口径无法补测；s600 与 s200 的旧口径差
  （如 zc_fkl FKL +46.4→+44.5）只反映延长训练，不能当污染修正读。
- 本镜像 bench-student 与 bench-pool 的 rollouts 为本地重采（vLLM seed 42），
  与 mass 镜像的对应轨迹不同采样种子，逐位数字不必相同，聚合口径互差见上表。

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
W=$REPO/outputs/holdout_zeroconf_20261211

# 全链（自带 reuse 守卫 + 干净性自检 + 新旧对照表）：
bash $W/run_holdout_zeroconf_20261211.sh

# 分步：
#   A1 bench rollouts   $PY -I $W/scripts/collect_holdout_rollouts.py \
#                         --queries-json $W/data/bench_student/<b>/queries.json \
#                         --n-samples 4 --out-dir $W/data/bench_student/<b>
#   A3/A4/B5 聚合       $PY -I $REPO/scripts/analysis/eval_holdout_kl.py \
#                         --data <rollouts.jsonl> --selected <selected.json> \
#                         --models base=$BASE zc_rkl_s600=$ZCR zc_fkl_s600=$ZCF sumrf=$SUMRF \
#                         --device cuda --chunk 64 --out <eval>/xxx.json
#                       bench 用 $REPO/scripts/analysis/eval_teacher_eval_kl.py --data-glob
#   A5/A6/B6 逐位置     $W/scripts/eval_holdout_position_kl.py / eval_holdout_bench_position.py
#   A7/B7 分象限        $W/scripts/analyze_holdout_quadrant_arms.py / analyze_holdout_bench_quadrants.py
#   A8 新旧对照         $W/scripts/summarize_holdout_disjoint_zeroconf.py --eval-dir $W/eval
```

脚本来源：`collect_holdout_rollouts.py` 等与 opd_test main 同名文件逐字节一致
（本仓库历史版本已过期，勿用本地 `scripts/analysis/` 里的旧拷贝）；本次新增的
`scripts/analysis/summarize_holdout_disjoint_zeroconf.py` 与
`scripts/analysis/run_holdout_zeroconf_20261211.sh`（全链 runner）随本次提交一并上传。
