# 换题 heldout 重评（修正 query 污染）— 20261127 熵门控七臂 step_0200

旧 repl64 held-out 与固定池训练共用同一批 16 个 query（query 级重叠 16/16，
只是重采轨迹），实测使 KL 降幅虚高。以下全部新集合的题目均未参与训练，
新结论一律以干净集为准；旧数字仅作历史对照（原文件未改动）。

## base 绝对 KL（分布偏移检查）

| 集合 | base RKL | base FKL |
|---|---:|---:|
| repl64(旧) | 0.3560 | 0.4359 |
| restdisjoint16 | 0.3989 | 0.4712 |
| bench-student | 0.4184 | 0.4901 |
| bench-pool | 0.3957 | 0.4428 |

restdisjoint16 与 repl64 的 base 绝对 KL 接近 ⇒ 分布偏移不是主因，
旧口径的虚高才是。bench 系题目分布 ≠ DAPO，量级差异含分布效应。

## 新旧对照（正 = 比 base 更接近 teacher；降幅 %）

新口径下 `restdisjoint16`（in-distribution 口径，train_rest 抽题）与
`bench-pool`/`bench-student`（off-distribution 口径，评测集题目）。
两个干净集合互差 ≤3pp 记为稳健。

| arm | 说明 | RKL(旧repl64) | FKL(旧repl64) | RKL(rest16) | FKL(rest16) | RKL(bench-pool) | FKL(bench-pool) | RKL(bench-stu) | FKL(bench-stu) | 稳健(互差≤3pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **bb_rkl** | broad-broad RKL (高bb3600, H_S/H_T 均>0.5 宽域) | +38.3% | +37.2% | +25.1% | +22.9% | +21.3% | +18.3% | +27.0% | +23.4% | RKL✓ FKL✓ |
| **he_rkl** | 高熵 RKL (H_S>1.0) | +35.1% | +34.1% | +24.2% | +20.4% | +19.7% | +17.2% | +26.1% | +21.0% | RKL✓ FKL✓ |
| **he_fkl** | 高熵 FKL (H_S>1.0) | +31.3% | +51.4% | +19.8% | +40.5% | +15.1% | +37.4% | +22.1% | +40.7% | RKL✓ FKL✓ |
| **shl_rkl** | H_S>1 & H_T<1 RKL (HL 象限) | +27.3% | -10.2% | +18.7% | -25.9% | +15.8% | -26.9% | +20.5% | -22.4% | RKL✓ |
| **slh_rkl** | H_S<1 & H_T>1 RKL (LH 象限) | +28.2% | +45.6% | +19.2% | +36.2% | +13.7% | +31.7% | +21.1% | +35.6% | RKL✓ FKL✓ |
| **ble_rkl** | 双低熵 RKL (H_S<1 & H_T<1, LL 象限) | +33.4% | +18.5% | +20.1% | -0.7% | +16.6% | -5.3% | +22.8% | +1.2% | RKL✓ FKL✓ |
| **ble_fkl** | 双低熵 FKL (H_S<1 & H_T<1, LL 象限) | +32.7% | +50.0% | +16.8% | +36.9% | +13.3% | +32.0% | +20.2% | +37.5% | FKL✓ |

- restdisjoint16: 64 traj / 103,774 pos

- bench-student: {'glob': '/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/holdout_bench_student_entropy7_20261211/*.jsonl', 'n_rows': 400, 'n_positions': 778057, 'benches': ['aime24', 'aime25', 'amc23'], 'max_response': 7168, 'note': 'teacher-generated benchmark trajectories; fixed, not in training'}

- bench-pool: 64 traj / 69,595 pos

## 口径提醒

- bench 系（bench-pool / bench-student）题目分布与 DAPO 训练分布不同，
  两者降幅差异含分布效应，不能全部归因「同题记忆」。
- 象限/熵分层见同目录 `QUADRANTS_zh.md`（LL 占 ~86% 质量，勿用 per-position 比值）。
- 旧 repl64 评测产物保留在各自实验目录下，未删除/未覆盖。
