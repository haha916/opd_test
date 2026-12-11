# 换题 heldout 重评（修正 query 污染）——熵门控七臂，2026-12-11

旧 held-out 集（`selected_repl_64.json`，repl64）与固定池训练**共用同 16 个 query**
（query 级重叠 16/16，只是轨迹重采），违反「held-out = 不同题目」的评测协议，实测使
KL 降幅虚高。本实验在**三套 prompt 级不相交的干净 heldout** 上重评本镜像现存的
20261127 熵门控七臂 step_0200 权重，并给出新旧对照。

opd_test 上已有的干净重评（joint4/bal_quad 八臂 `heldout_bench_20261209`、fkldom
四臂、mixed3arm 六臂、mass 三臂 + sumrf、zeroconf ext 两臂）按任务要求**全部跳过**；
本镜像 `outputs/` 下还留有完整权重且未覆盖的只剩下表七臂。

## 实验模型

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | **Qwen3-1.7B** | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照，逐段全词表重算，无缓存） | **Qwen3-4B-Instruct-2507** | `/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507` |
| 被评 ① `bb_rkl` | `highbb_full_rkl_lr3e6_20261127/train/step_0200` | broad-broad RKL（`broad_broad` flag） |
| 被评 ② `he_rkl` | `highent1_full_rkl_lr3e6_20261127/train/step_0200` | 高熵 RKL（H_S>1.0） |
| 被评 ③ `he_fkl` | `fkl_full10_lr3e6_20261127/train/step_0200` | 高熵 FKL（H_S>1.0，与 ② 同位换 loss） |
| 被评 ④ `shl_rkl` | `stu_high_tea_low_rkl_lr3e6_20261127/train/step_0200` | HL 象限 RKL（H_S>1 & H_T<1） |
| 被评 ⑤ `slh_rkl` | `stu_low_tea_high_rkl_lr3e6_20261127/train/step_0200` | LH 象限 RKL（H_S<1 & H_T>1） |
| 被评 ⑥ `ble_rkl` | `both_low_ent_rkl_lr3e6_20261127/train/step_0200` | LL 象限 RKL（H_S<1 & H_T<1） |
| 被评 ⑦ `ble_fkl` | `both_low_ent_fkl_lr3e6_20261127/train/step_0200` | LL 象限 FKL（与 ⑥ 同位换 loss） |

七臂均为 Qwen3-1.7B 固定轨迹训练（200 步 / lr 3e-6 / bs 64 / seed 0），训练位置来自
各自熵门控 mask（flag 见上表）。

## 数据口径（三套 prompt 级不相交 heldout，题目均未参与训练）

1. **restdisjoint16**（in-distribution 口径）：与 mass/zeroconf 重评**逐字节同一份**
   （queries.json prompt_ids 与 blob `19902a8` 完全一致；base rollouts 直接取自
   opd_test `results/holdout_disjoint_mass_20261211/data/restdisjoint16/`，103,774 pos）。
   16 题 seed 0 抽自 `train_rest.parquet`（OPD-5120 split 补集），对 OPD-5120 全量
   5,110 个唯一 prompt-key ban。本地曾另采一份（101,144 pos，vLLM 未固定 seed），
   为跨镜像可比换用 canonical 后重跑。
2. **bench-student**（off-distribution 口径）：aime24(30)+aime25(30)+amc23(40) 全
   100 题 × 4 条 base rollout = 400 traj / 778,057 pos（本地重采，与 mass/zeroconf
   同题集同协议）。
3. **bench-pool**（象限分析口径）：与全系列同一份 16 题（math500×8、aime24×2、
   aime25×2、amc23×2、minerva×2，seed 0 分层；queries.json 与 blob `0beedc8`
   一致，与 DAPO-Math-17k 全量 17,391 题剥样板后文本 dedup，零重叠）× 每题 64 条
   base rollout → seed 0 选 4/题（`heldout_selected_64.json` 与 blob `0999142c`
   一致）= 64 traj / 69,595 pos。

采样协议 = 训练池：base 学生 vLLM，T=1.0、top_p=1.0、max 7168 tokens、stop
`<|im_end|>`/`<|endoftext|>`；prompt 用 base tokenizer `enable_thinking=False`
（nothink）编码。teacher logp 由 eval 脚本逐段全词表重算，不使用任何缓存。

**干净性自检（全过）**：

- restdisjoint16 与 OPD-5120（5,110 个唯一 prompt-key ban）重叠 **0/16**；与训练
  16 题（`outputs/multiquery_fixed_20261109/rollouts.jsonl` 的 prompt_ids）重叠
  **0/16**。
- bench 系题目来自外部评测集 parquet，与训练分布天然不相交；bench-pool 16 题由
  建题脚本与 DAPO 全量 dedup（`dedup-skip 0`，零重叠）。
- 旧 eval 产物一律不删不覆盖：全部新文件在 `outputs/heldout_entropy7_20261211/`；
  各臂 repl64 旧 json 原样保留在各自 `*_20261127/eval/` 下。
- 本地 bench-pool 产物与全系列 canonical（queries blob `0beedc8` / selected blob
  `0999142c` / selected 位置数 69,595）逐项一致 ⇒ 跨镜像可直接比数字。

## base 绝对 KL（分布偏移检查）

| 集合 | base RKL | base FKL |
|---|---:|---:|
| repl64（旧，同 16 训练 query） | 0.3560 | 0.4359 |
| restdisjoint16 | 0.3989 | 0.4712 |
| bench-student | 0.4184 | 0.4901 |
| bench-pool | 0.3957 | 0.4428 |

新集合的 base 绝对 KL 与 repl64 同量级 ⇒ 分布偏移不是主因，旧口径的**虚高**才是。

## 主结果（正 = 比 base 更接近 teacher；完整表见 `eval/holdout_disjoint_summary.md`）

| arm | ΔRKL rest16 | ΔFKL rest16 | ΔJSD rest16 | ΔRKL bench-stu | ΔFKL bench-stu | ΔRKL pool | ΔFKL pool | 旧 repl64 ΔRKL/ΔFKL |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| bb_rkl | +25.1% | +22.9% | +18.1% | +27.0% | +23.4% | +21.3% | +18.3% | +38.3 / +37.2 |
| he_rkl | +24.2% | +20.4% | +17.0% | +26.1% | +21.0% | +19.7% | +17.2% | +35.1 / +34.1 |
| he_fkl | +19.8% | **+40.5%** | +20.9% | +22.1% | **+40.7%** | +15.1% | **+37.4%** | +31.3 / +51.4 |
| shl_rkl | +18.7% | **−25.9%** | +3.5% | +20.5% | **−22.4%** | +15.8% | **−26.9%** | +27.3 / −10.2 |
| slh_rkl | +19.2% | +36.2% | +18.8% | +21.1% | +35.6% | +13.7% | +31.7% | +28.2 / +45.6 |
| ble_rkl | +20.1% | **−0.7%** | +9.5% | +22.8% | **+1.2%** | +16.6% | **−5.3%** | +33.4 / +18.5 |
| ble_fkl | +16.8% | **+36.9%** | +18.5% | +20.2% | **+37.5%** | +13.3% | **+32.0%** | +32.7 / +50.0 |

**六条结论**：

1. **方向全部保持，量级 ≈ 旧口径的 6-7 折**：RKL 降幅 new/old 比值 0.51~0.69
   （中位 0.66），FKL 0.60~0.79——repl64 确实系统性虚高，与 joint4/bal_quad
   系重评的「6-7 折」一致。
2. **RKL 臂泛化成立**：五个 RKL 臂换题后 RKL 降幅 +13.7~+25.1%（三套集合一致），
   熵门控 RKL 蒸馏的正迁移不依赖同题记忆。
3. **两套干净集合互差 ≤3pp 记稳健**：7 臂中 5 臂 RKL/FKL 全部 ≤3pp；
   `shl_rkl` FKL（rest16 −25.9 vs bench-stu −22.4，差 3.5pp）与 `ble_fkl` RKL
   （16.8 vs 20.2，差 3.4pp）略超阈值但方向、量级一致。
4. **RKL 臂的 FKL 代价换题后放大**：`shl_rkl`（HL-RKL）FKL −10.2%→−22~−27%
   （放大 2 倍多）；`ble_rkl`（LL-RKL）FKL +18.5%→−5.3~+1.2%（翻负/归零）——
   旧口径下的 FKL「副收益」是同题污染伪影。与 bal_quad 重评的 HL-RKL
   （−9.5→−26.1）、LL-RKL（→−2.5）同型。
5. **FKL 臂主收益稳健**：`he_fkl` 的 FKL 降幅 +37~+41%（同位 RKL 臂 `he_rkl`
   的 2.0 倍）；`ble_fkl` +32~+38%（同位 `ble_rkl` 的 FKL 收益换题后归零，两者
   符号都翻转）——但两臂 RKL 侧增益被砍半，旧口径高估了 FKL 臂的「全面性」。
6. **bench-pool 系统性低 3-6pp**：eval-benchmark 题族（math500 为主）比 DAPO
   族两套低一截，属题目分布效应（见口径提醒），方向与排序不受影响。

分 benchmark（aime24 / aime25 / amc23 单独看，`eval/bench_student_bybench.md`）：
上述所有结论在每个 benchmark 内部均成立，无单一数据集伪影。

## 象限/熵分层（详见 `eval/QUADRANTS_zh.md`）

按 base 熵象限（H_S/H_T 全词表，阈值 1.0；HH 6.8% / HL 3.2% / LH 3.8% /
LL 86.2%）：

- **RKL 臂坍缩**：`shl_rkl` ΔH_S HH/HL −0.60/−0.60，`ble_rkl` −0.49/−0.56，
  `bb_rkl` −0.22/−0.36，`he_rkl` −0.23/−0.35 —— 熵签名与旧口径分析一致。
- **FKL 臂扩张**：`he_fkl` LH +0.51 / HH +0.17，`ble_fkl` LH +0.48，
  `slh_rkl` LH +0.42 —— LH 系高熵教师处靠「铺开分布」而非坍缩。
- **`shl_rkl` 溢出伤害**：目标 HL 内 RKL +28.6% 最好，但 HH FKL −33.1%、
  LL FKL −34.7%（LL 占 86% 质量，把聚合拖到 −22~−27%），同 bal_quad 的
  HL-RKL 溢出模式。
- `slh_rkl`（LH-RKL）在目标象限 LH：RKL +31.1%、FKL +52.7% 且熵扩张 +0.42，
  复现 bal_quad 里 lh_rkl 的「LH 臂双正迁移 + 扩张」行为。

## 文件清单

| 文件 | 内容 |
|---|---|
| `README_zh.md` | 本文件 |
| `benchpool/queries.json` | 16 题清单（= 全系列 blob `0beedc8`） |
| `benchpool/heldout_selected_64.json` | 每题 4 条的轨迹索引（= blob `0999142c`） |
| `eval/holdout_restdisjoint.json` | 协议 1 聚合（base+7 臂合并） |
| `eval/bench_student_kl.json` | 协议 2 聚合（合并，含 by_bench） |
| `eval/bench_student_bybench.md` | 分 benchmark 表 |
| `eval/benchpool_group.json` | 协议 3 聚合（合并） |
| `eval/holdout_disjoint_summary.md` | 新旧对照总表 |
| `eval/QUADRANTS_zh.md` / `.json` | base 熵象限分层（池化降幅 + ΔH_S） |
| `eval/positions_g{1,2,3}.npz` | 逐位置数据：traj/pos/ht + 8 模型 × rkl/fkl/hs（69,595 行） |

组划分：g1 = base+bb_rkl+he_rkl+he_fkl+shl_rkl，g2 = base+slh_rkl+ble_rkl+ble_fkl，
g3 = base+ble_fkl（32GB 卡防 OOM，base+4 / base+3）。

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
# 1) 数据（本仓库已含全部所需脚本）
#    restdisjoint16 直接复用 results/holdout_disjoint_mass_20261211/data/restdisjoint16/
#    bench-student / bench-pool 由 runner 内建（reuse 守卫，可断点续跑）
bash scripts/analysis/run_heldout_entropy7_20261211.sh   # 全流程 ~35 分钟（5090）
# 2) 汇总 + 象限表由 runner 第 7/8 步自动生成
$PY -I scripts/analysis/summarize_holdout_entropy7_20261211.py
```

runner 步骤：bench-student 采集 → bench-pool 建池（queries→rollouts→teacher→select）
→ 三套聚合评测（teacher+base+4 臂/组）→ 逐位置 npz（base+3 臂/组）→ 象限表 → 新旧对照。

## 口径提醒

- bench 系（bench-pool / bench-student）题目分布与 DAPO 训练分布不同，量级差异
  含分布效应，与 repl64 的对比不能全部归因「同题记忆」；但 base 绝对 KL 同量级
  （0.40-0.42 vs 0.356）说明效应主要来自虚高而非偏移。
- LL 占 bench-pool 86.2% 质量，勿用 per-position 比值，看池化 %red。
- 旧 repl64 口径数字（本文「旧」列）只作历史对照；引用结论一律以三套干净集为准。
