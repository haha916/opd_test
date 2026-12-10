# 换题 heldout 重评：fkl_rkl_dom 四臂（heldout_bench_fkldom_20261210）

旧 repl64 heldout（`selected_repl_64.json`）与固定池训练共用 16 个训练 query（query 级
16/16 重叠，只换轨迹），KL 降幅虚高。本实验按 `heldout_bench_20261209` 同款协议，用
**评测集题目**（题目级不相交）重评 `fkl_rkl_dom_20261201` 四臂 step_0200，并做
分象限 / 熵分析。

## 实验模型

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | Qwen3-1.7B | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照） | Qwen3-4B-Instruct-2507 | logp 由 eval 全词表重算 |
| 被评测四臂 step_0200 | `fkl_rkl_dom_20261201` | `outputs/fkl_rkl_dom_20261201/{fkldom,rkldom}_{rkl,fkl}/train/step_0200` |

四臂均为 Qwen3-1.7B：同一批 64 条固定轨迹（16 个训练 query），每臂只在各自 flag 位置上
（FKL-dom = FKL≥0.1 且 FKL>3×RKL；RKL-dom = RKL≥0.1 且 RKL>3×FKL）施加对应 loss
（RKL 或 FKL），200 步 / lr 3e-6 / bs 64 / seed 0。

## heldout 数据

- **与 `heldout_bench_20261209` 完全相同的 16 题**（`queries.json` 从
  `opd_test/bench-heldout-20261209` 分支恢复：MATH-500×8、AIME24/25×2+2、AMC23×2、
  Minerva×2，seed 0；剥指令样板后与 DAPO-Math-17k 全量 dedup，零重叠）。
- 学生 base 重新采样（fresh）：64 条/题（T=1.0 / top_p 1.0 / max 7168）→ 每题选 4 条
  = **64 traj / 69,595 pos**（rollout 均长 ~1,100 token）。
- 全流程 ~6 分钟（rollouts 4.5 分钟 + teacher logp + select + 两组逐位置评测）。

## 主结果（bench-pool 口径，正 = 比 base 更接近 teacher；括号 = repl64 旧口径）

| arm | ΔRKL | ΔFKL | ΔJSD |
|---|---:|---:|---:|
| fkldom_rkl | **+15.3** (+28.5) | **+36.6** (+48.5) | +18.0 |
| fkldom_fkl | **−5.3** (+13.5) | +45.7 (+56.5) | +13.2 |
| rkldom_rkl | +9.1 (+17.2) | **−85.8** (−74.2) | −9.7 |
| rkldom_fkl | **+18.1** (+29.2) | −7.6 (+4.4 翻负) | +8.1 |

base 聚合：RKL 0.3957 / FKL 0.4428 / JSD 0.0551（repl64 旧 base RKL 0.356 / FKL 0.436，
绝对水平接近——分布偏移不是主因，污染虚高才是）。

与 `heldout-disjoint-20261209`（restdisjoint16 + bench-student 口径，同四臂）互差 ≤3pp，
三套干净口径互相印证。

**四条结论**：

1. 泛化成立但 repl64 偏乐观：污染虚高 RKL ~6–14pp、FKL ~4–12pp（量级约 6-7 折）。
2. `rkldom_rkl` 换题后 RKL 只剩 +9.1%，FKL −85.8%（全臂最差）——RKL-dom 位置上的
   RKL 训练在未见题上 FKL 代价最大。
3. `rkldom_fkl` 的 FKL 由 +4.4% 翻成 −7.6%：旧集"不降"实为"略变差"，与 joint4 的
   `hl_rkl` 同型。
4. `fkldom_fkl` 的 FKL 降幅第一（+45.7%）但 RKL 翻负（−5.3%）：FKL 臂的 RKL 代价
   在聚合口径显形（LL 象限 RKL −28.6% 拖累）。

## 分象限 / 熵（`QUADRANTS_zh.md`，base 熵象限 H 阈值 1.0；HH 6.8% / HL 3.2% / LH 3.8% / LL 86.2%）

- **rkldom_rkl = 溢出伤害最重**：FKL 在 HH −95.7%、LH −78.4%、LL −91.5%，同时熵
  强坍缩（ΔH_S −0.32~−0.84）——"RKL 臂伤 FKL"集中在所有非训练区域。
- **fkldom_fkl = 熵扩张实现 FKL 改善**：LH FKL +67.7%（ΔH_S +0.83）、HH +36.3%
  （ΔH_S +0.45）——跟随高熵教师铺开分布，非坍缩；但 LL RKL −28.6%（熵 +0.10 的
  代价），把聚合 RKL 拖负。
- **fkldom_rkl = 最均衡**：四象限 RKL/FKL 全正（RKL +16~31% / FKL +21~56%），
  熵几乎不动（ΔH_S −0.15~+0.41，LL 仅 +0.03）。
- **rkldom_fkl 行为像 RKL 臂**：RKL 降幅最大（HL +26.5%、LL +17.7%）靠熵收缩
  （HH/HL −0.27/−0.38），FKL 在 HH/LL 接零/翻负——RKL-dom 位置 + FKL loss 的
  梯度仍以锐化为主。

熵签名与 `heldout_bench_20261209`（bal_quad 八臂）一致：FKL 臂扩张 / RKL 臂坍缩 /
fkldom_rkl 居中。

## 文件清单

| 文件 | 内容 |
|---|---|
| `README_zh.md` | 本文件 |
| `queries.json` | 16 题清单（与 heldout_bench_20261209 同源） |
| `heldout_selected_64.json` | 每题 4 条的轨迹选择 |
| `QUADRANTS_zh.md` | 象限分层全表（池化降幅 + ΔH_S） |
| `eval/group_fkldom.json` | 四臂聚合 RKL/FKL/JSD |
| `eval/positions_g{1,2}.npz` | 逐位置数据：traj/pos/ht + 5 模型 × rkl/fkl/hs（69,595 行） |

配套的另外两套干净口径（同四臂，见 `results/fkldom_restdisjoint_20261210/`）：
restdisjoint16（train_rest 未见表）+ bench-student（aime24/25+amc23 学生轨迹），
汇总 `holdout_disjoint_summary.md`。

## 复现

```bash
PY=/root/miniconda3/envs_verl_opd  # verl_opd env
bash scripts/analysis/run_heldout_bench_fkldom_20261210.sh   # 本实验一条命令
bash scripts/analysis/run_holdout_restdisjoint_fkldom_20261210.sh  # restdisjoint16 + bench-student
```

口径提醒：bench heldout 题目分布与 DAPO 不同，量级差异含分布效应，与 repl64 的
对比不能全部归因「同题记忆」。
