# 换题 heldout 重评：mixed_loss_3arm 六臂（heldout_bench_mixed3arm_20261210）

旧 repl64 heldout（`selected_repl_64.json`）与固定池训练共用 16 个训练 query（query 级
16/16 重叠，只换轨迹），KL 降幅虚高。本实验按 `heldout_bench_fkldom_20261210` 同款协议，
用**评测集题目**（题目级不相交）重评 `mixed_loss_3arm_20261202` 六臂 step_0200，并做
分象限 / 熵分析。配套的 restdisjoint16 + bench-student 两套干净口径见
`results/mixed3arm_restdisjoint_20261210/`。

## 实验模型

| 角色 | 模型 | 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | Qwen3-1.7B | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照） | Qwen3-4B-Instruct-2507 | logp 由 eval 全词表重算 |
| 被评测六臂 step_0200 | `mixed_loss_3arm_20261202` | `outputs/mixed_loss_3arm_20261202/{arm}/train/step_0200` |

六臂均为 Qwen3-1.7B，在**同一批 760 个位置**（380 HL + 380 LH，joint4 配对抽样）上
按不同逐位置 loss 分配训练（200 步 / lr 3e-6 / bs 64 / seed 0）：

| arm | HL 380 | LH 380 | 备注 |
|---|---|---|---|
| `double_fkl` | 全 FKL | 全 FKL | |
| `sum_rkl_fkl` | RKL+FKL | RKL+FKL | 逐位置求和 |
| `reverse` | 全 FKL | 全 RKL | `benefit`（HL→RKL/LH→FKL）的对调臂；benefit 权重已删 |
| `lh_rule` / `lh_rule_rev` | 全 FKL | 规则 190 RKL + 190 FKL | rev 为 LH 对调 |
| `lh_rand_s1` | 全 FKL | 随机 190 RKL + 190 FKL | 种子 20261204；s2/s3 权重已删 |

（`benefit` / `half` / `lh_rand_s2` / `lh_rand_s3` 权重已删，本轮不在范围内；旧 repl64
口径它们的数字保留在 `holdout_disjoint_summary.md` 之外的历史文件里。）

## heldout 数据

- **与 `heldout_bench_fkldom_20261210` 完全相同的 16 题**（queries.json 直接复用
  opd_test main 上的同一份：MATH-500×8、AIME24/25×2+2、AMC23×2、Minerva×2，seed 0；
  剥指令样板后与 DAPO-Math-17k 全量 dedup，零重叠）。
- 学生 base 重新采样（fresh）：64 条/题（T=1.0 / top_p 1.0 / max 7168，均长 1,078、
  零截断）→ 每题选 4 条 = **64 traj / 67,107 pos**。
- 全流程 ~8 分钟（rollouts 5.5 分钟 + teacher logp + select）+ 聚合 3 组 ~2.3 分钟 +
  逐位置 3 组 ~2.6 分钟。

## 主结果（bench-pool 口径，正 = 比 base 更接近 teacher；括号 = repl64 旧口径）

| arm | ΔRKL | ΔFKL | ΔJSD |
|---|---:|---:|---:|
| double_fkl | **+12.8** (+26.2) | **+30.4** (+43.9) | +13.8 |
| sum_rkl_fkl | **+14.4** (+27.9) | **+25.2** (+39.9) | +13.0 |
| lh_rand_s1 | **+14.0** (+27.5) | **+28.0** (+41.7) | +13.6 |
| reverse | **+15.2** (+28.8) | **+24.8** (+38.8) | +13.2 |
| lh_rule | **+13.5** (+27.4) | **+27.4** (+41.8) | +13.2 |
| lh_rule_rev | **+13.9** (+27.8) | **+27.9** (+41.8) | +13.5 |

base 聚合：RKL 0.3880 / FKL 0.4273 / JSD 0.0528（repl64 旧 base RKL 0.356 / FKL 0.436，
绝对水平接近——分布偏移不是主因，污染虚高才是）。

### 三套干净口径互证（每臂 RKL / FKL 降幅）

| arm | restdisjoint16 | bench-student | bench-pool |
|---|---|---|---|
| double_fkl | +19.9 / +37.7 | +21.2 / +36.1 | +12.8 / +30.4 |
| sum_rkl_fkl | +21.5 / +33.0 | +22.7 / +31.6 | +14.4 / +25.2 |
| lh_rand_s1 | +21.2 / +35.5 | +22.3 / +33.6 | +14.0 / +28.0 |
| reverse | +22.1 / +32.1 | +23.3 / +30.7 | +15.2 / +24.8 |
| lh_rule | +21.0 / +35.2 | +22.2 / +33.8 | +13.5 / +27.4 |
| lh_rule_rev | +21.2 / +35.3 | +22.5 / +33.9 | +13.9 / +27.9 |

restdisjoint16 与 bench-student（两条 in-distribution 干净集）互差 **≤2.0pp**；
bench-pool 再低 ~6–8pp，含 bench 题分布效应（题分布 ≠ DAPO）。

**四条结论**：

1. **泛化成立但 repl64 偏乐观**：干净集（restdisjoint/bench-student）RKL +20~23% vs
   旧 +26~29%（虚高 ~5–7pp）、FKL +31~36% vs +39~44%（虚高 ~4–8pp）；量级约为
   旧口径的 **76–86%（约 8 折）**，比 fkldom 镜像病态臂的 6-7 折温和（本批臂没有
   翻负案例）。
2. **六臂全健康，无翻负、无溢出伤害**：四象限 RKL/FKL %red 全正（连 LL 象限都有
   RKL +4.7~8.5% / FKL +19~25%）。与 fkldom 镜像 `rkldom_rkl` FKL −85.8%、
   `rkldom_fkl` 翻负形成对照——同一批 760 点只换 loss 标签的混合分配没有产生
   方向冲突臂。
3. **熵签名跟随教师熵形状，非坍缩**：LH（H_T=1.38，高教师熵）全臂扩张
   ΔH_S **+0.29~+0.42**，且 FKL 份额越高扩张越大（double_fkl +0.42 > lh_* +0.33~0.37
   > reverse +0.29）；HL（H_T=0.61，低教师熵）全臂收缩 **−0.16~−0.26**，RKL 型
   处理越多收缩越强（reverse −0.26 > double_fkl −0.16）；LL（87% 质量）熵近不动
   （+0.01~+0.02）。没有出现 RKL 系坍缩签名（ΔH_S −0.4~−0.6）。
4. **臂间差异持续很小**：同口径任意两臂差 ≤2.4pp（RKL）/ ≤5.6pp（FKL），排序跨
   三口径不稳定——与 12-04 lh_rand_ctrl 的「10 臂两两全 ns」一致；换题重评后，
   「分配方式」的效应仍远小于「训练 vs 不训练」。

## 分象限 / 熵（`QUADRANTS_zh.md`，base 熵象限 H 阈值 1.0；HH 6.4% / HL 3.0% / LH 3.4% / LL 87.1%）

象限占比与 base 绝对 KL 与 fkldom 镜像几乎一致（同 16 题 + 同 base），跨镜像可比。

## 文件清单

| 文件 | 内容 |
|---|---|
| `README_zh.md` | 本文件 |
| `queries.json` | 16 题清单（复用 fkldom redo 同一份） |
| `heldout_selected_64.json` | 每题 4 条的轨迹选择（seed 0） |
| `QUADRANTS_zh.md` / `QUADRANTS_zh.json` | 象限分层全表（池化降幅 + ΔH_S） |
| `eval/group_mixed3arm.json` | 六臂聚合 RKL/FKL/JSD（3 组 merge） |
| `eval/positions_g{1,2,3}.npz` | 逐位置数据：traj/pos/ht + 每组 3 模型 × rkl/fkl/hs（67,107 行） |

配套（同六臂，见 `results/mixed3arm_restdisjoint_20261210/`）：restdisjoint16
（train_rest 未见表）+ bench-student（aime24/25+amc23 学生轨迹），汇总
`holdout_disjoint_summary.md`（新旧并列，含 teacher-eval 参照行）。

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
bash scripts/analysis/run_holdout_restdisjoint_mixed3arm_20261210.sh   # 协议 1+2
bash scripts/analysis/run_heldout_bench_mixed3arm_20261210.sh          # 协议 3
```

注意：runner 里的 merge 步骤曾有一个 argv 截取 bug（已修复），旧跑法需手动
merge `*_g1.json`/`*_g2.json`（本镜像产物已是 merge 后的最终文件）。

口径提醒：bench heldout 题目分布与 DAPO 不同，bench-pool 与 restdisjoint 的量级差
（~6–8pp）含分布效应，与 repl64 的对比不能全部归因「同题记忆」。
