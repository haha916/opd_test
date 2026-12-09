# 换题 heldout 实验（heldout_bench_20261209）

旧 repl64 heldout（`selected_repl_64.json`）与训练共用同一批 16 题（query 级重叠 16/16，
只是换轨迹），不满足 README「held-out = 不同题目」的评测协议。本实验改用**评测集题目**
生成学生 base 固定轨迹，构成题目级不相交的 heldout，重测 bal_quad_20261128 八臂。

## 实验模型

| 角色 | 模型 | 路径 / 说明 |
|---|---|---|
| 学生 base（生成 heldout 轨迹 + 对照） | **Qwen3-1.7B** | `/root/autodl-tmp/models/models/Qwen3-1.7B` |
| teacher（KL 参照、heldout 轨迹逐 token logp） | **Qwen3-4B-Instruct-2507** | `/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507` |
| 被评测的固定轨迹模型 ×8 | **bal_quad_20261128 八臂 step_0200** | `outputs/bal_quad_20261128/{hh,hl,lh,ll}_{rkl,fkl}/train/step_0200` |

八臂均为 Qwen3-1.7B：在 64 条训练固定轨迹上，每臂只对各自象限的 **1,400 个位置**
施加对应 loss（RKL 或 FKL）训练 **200 步 / lr 3e-6 / bs 64 / seed 0**（ll 两臂实体在
`/root/ckpts/bal_quad_20261128/`，outputs 下为软链）。象限 = base 学生熵 × 教师熵
（阈值 1.0，top-60 union 口径）加 `base top-1 RKL>0.2` 底线。镜像中其余 33 个历史
固定轨迹 run 权重已删，仅存 config/metrics，无法评测。

## heldout 数据

- 16 题：MATH-500×8、AIME24×2、AIME25×2、AMC23×2、Minerva×2（seed 0 分层抽样），
  剥掉公共指令样板后与 DAPO-Math-17k 全量 17,391 题文本 dedup，**零重叠**
  （清单见 `queries.json`）。
- 学生 base vLLM 采样 64 条/题（T=1.0 / top_p 1.0 / max 7168 / stop `<im_end>`），
  与 20261109 训练池协议一致；每题 seed 0 抽 4 条 = **64 条轨迹 / 70,175 个位置**
  （rollout 均长 1,052 token，仅 1 条截断）。
- 全流程 11 分钟（建池 6.5 分钟 + 8 臂聚合评测 5 分钟）。

## 主结果（正 = 比 base 更接近 teacher）

| arm | ΔRKL | ΔFKL | ΔJSD | （repl64 旧口径 ΔRKL / ΔFKL） |
|---|---:|---:|---:|---|
| HH-RKL | +18.9% | +15.3% | +12.9% | +32.2 / +32.2 |
| HH-FKL | +16.0% | +30.2% | +15.9% | +29.7 / +44.9 |
| HL-RKL | +16.5% | **−26.1%** | +2.9% | +25.5 / −9.5 |
| HL-FKL | +17.5% | +15.1% | +12.6% | +30.6 / +30.7 |
| LH-RKL | +14.5% | +27.2% | +14.2% | +26.7 / +42.0 |
| LH-FKL | +10.3% | **+39.2%** | +16.1% | +22.6 / +51.1 |
| LL-RKL | +14.7% | **−2.5%** | +6.2% | +25.6 / +16.9 |
| LL-FKL | +13.2% | +30.8% | +14.6% | +26.4 / +45.1 |

base 聚合：RKL 0.3978 / FKL 0.4453 / JSD 0.0550。

**四条结论**：

1. 泛化成立但 repl64 偏乐观：八臂 RKL 全部 +10~19%，量级约为同题口径的 6-7 折。
2. RKL 臂的 FKL 代价换题后放大：HL-RKL −9.5%→−26.1%，LL-RKL 转负（−2.5%）。
3. LH→FKL 稳（两套口径 FKL 降幅都是第一）；HL→RKL 在 heldout 聚合口径不成立
   （HL-FKL RKL +17.5% ≥ HL-RKL +16.5% 且 FKL 不受伤）。
4. 「错配臂不迁移」只在 teacher 口径成立；两套 heldout 上 LH-RKL / HL-FKL 的
   FKL 都正迁移。

## 象限分层（详见 `QUADRANTS_zh.md`）

按 base 熵象限（HH 4,728 / HL 2,261 / LH 2,605 / LL 60,581=86%）：

- HL-RKL 聚合 FKL 恶化 = 溢出伤害：自身象限仅 −6.9%，HH −33.1%、LL −31.1%
  （86% 质量在 LL，把聚合拖负）；ll_rkl 同型（HH −19.8%）。
- lh_fkl 目标象限 FKL +58.4%（lh_rkl +47.4%），靠**熵扩张**（ΔH_S +0.60/+0.36）
  实现，非坍缩；HL 内部 hl_fkl RKL +27.5% ≈ hl_rkl +29.8% 但无 FKL/熵代价。
- 熵签名三分类：RKL 臂坍缩（−0.43~−0.61）；LH 系 FKL 臂扩张；hl_fkl 是 FKL 臂
  中的异类（HH/HL 熵 −0.11/−0.33，行为像 RKL 臂），再次印证 11-28 的
  「HL-FKL 的 FKL 梯度退化为锐化」。

## 文件清单

| 文件 | 内容 |
|---|---|
| `README_zh.md` | 本文件 |
| `queries.json` | 16 题清单（题面、prompt_ids、ground_truth、分 benchmark） |
| `heldout_selected_64.json` | 每题 4 条的轨迹索引（指向 teacher_logp.jsonl 行号） |
| `QUADRANTS_zh.md` / `.json` | 象限分层全表（池化降幅 + ΔH_S） |
| `eval/group_*.json` | 8 臂聚合 RKL/FKL/JSD（base+2 臂/组） |
| `eval/positions_g{1,2,3}.npz` | 逐位置数据：traj/pos/ht + 9 模型 × rkl/fkl/hs（70,175 行） |

## 复现

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
# 1) 建池（queries -> rollouts -> teacher logp -> select）
$PY -I scripts/analysis/build_heldout_bench_pool.py --stage all
# 2) 八臂聚合评测
bash scripts/analysis/run_heldout_bench_eval_20261209.sh
# 3) 逐位置（3 组防 OOM）+ 象限表
$PY -I scripts/analysis/eval_holdout_bench_position.py --models base=... hh_rkl=... ... \
  --out outputs/heldout_bench_20261209/eval/positions_g1.npz   # 每组 base+3 臂
$PY -I scripts/analysis/analyze_holdout_bench_quadrants.py \
  --positions outputs/heldout_bench_20261209/eval/positions_g{1,2,3}.npz \
  --out outputs/heldout_bench_20261209/QUADRANTS_zh.md
```

口径提醒：bench heldout 题目分布与 DAPO 不同，量级差异含分布效应，与 repl64 的
对比不能全部归因「同题记忆」。
