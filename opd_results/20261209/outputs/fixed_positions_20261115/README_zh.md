# 固定位置：高 KL × 中等学生熵 × 低教师熵

来源：`/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/long_run_20261112/rkl`（full-RKL 500 步，step 1 / step 500）。RKL1、H_S、H_T 在 base 计算；dR=RKL1−RKL500。

| flag | 条件 | 位置数 | 占池 | 覆盖轨迹 | 每条轨迹 min/med/max | 占总 dR | dR 中位 | 相对降幅 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kl1_hs02_12_ht02 | RKL1≥1, H_S∈[0.2,1.2), H_T<0.2（主） | 1585 | 1.83% | 64/64 | 7/21/83 | 28.3% | 1.705 | 87.0% |
| kl03_hs02_12_ht02 | RKL1≥0.3, H_S∈[0.2,1.2), H_T<0.2 | 2810 | 3.24% | 64/64 | 13/38/149 | 31.5% | 0.808 | 86.0% |
| kl1_hs02_12_ht06 | RKL1≥1, H_S∈[0.2,1.2), H_T<0.6 | 2517 | 2.90% | 64/64 | 9/34/135 | 35.7% | 1.361 | 78.4% |
| kl1_hs01_15_ht02 | RKL1≥1, H_S∈[0.1,1.5), H_T<0.2 | 1752 | 2.02% | 64/64 | 9/23/90 | 31.9% | 1.755 | 85.9% |
| kl1_hs02_12_ht02_s0gt1 | 主 + s0>1%（教师 top1 被学生包含） | 1546 | 1.78% | 64/64 | 6/21/82 | 27.8% | 1.735 | 87.6% |
| kl1_hs02_12_ht02_s0gt5 | 主 + s0>5% | 1484 | 1.71% | 64/64 | 6/20/80 | 25.7% | 1.718 | 87.8% |
| kl1_hs02_12_ht02_same_top1 | 主 + 学生 top1 = 教师 top1 | 771 | 0.89% | 64/64 | 3/10/37 | 8.7% | 1.386 | 90.6% |
| kl1_hs02_12_ht02_diff_top1 | 主 + 教师 top1 被包含但学生 top1 不同 | 775 | 0.89% | 64/64 | 2/10/45 | 19.1% | 2.466 | 83.4% |
| kl1_hs02_12_ht02_uncov | 主 + 教师 top1 未被包含（s0≤1%） | 39 | 0.04% | 29/64 | 0/0/3 | 0.5% | 0.417 | 4.2% |
| rand_same_size_1585 | 同规模随机对照（按轨迹分层，seed 0） | 1585 | 1.83% | 64/64 | 7/21/83 | 1.9% | 0.000 | 67.1% |

## 主 set 的结构：教师尖峰是否被学生包含

- 教师 top1 置信度 qT 中位 0.9959，qT≥0.9 占 100.0%（教师都很尖）。
- 学生给教师 top1 的概率 s0 中位 0.4726；s0>1% 占 97.5%，s0>5% 占 93.6%。
- 学生 top1 就是教师 top1：48.6%；学生 top1 不同但教师 top1 被包含：48.9%；教师 top1 未被包含（s0≤1%）：2.5%。
- 1% support：J=1 13.5%，部分重合 84.9%，J=0 1.6%；教师 1% support 平均 1.32 个 token，学生 2.62 个，教师 support 覆盖率均值 0.959。
所以主 set 绝大多数是“教师尖峰在学生的支撑集内，但学生分布更宽/未必以它为 top1”的位置；只有约 2.5% 是教师尖峰完全没被学生包含。

## 训练命令（200 步，固定位置）

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
S=scripts/analysis/train_fixed_pool_position_mask.py
$PY $S \
  --positions-npz outputs/fixed_positions_20261115/kl_hs_ht_positions.npz \
  --flag kl1_hs02_12_ht02 --steps 200 \
  --out-dir outputs/fixed_positions_20261115/kl1_hs02_12_ht02
```

评测沿用固定协议：aime24/aime25/amc23，n=4，32k，非 thinking，base tokenizer（`scripts/eval/eval_ckpt_bench.py --tokenizer-path /root/autodl-tmp/models/models/Qwen3-1.7B`）。
