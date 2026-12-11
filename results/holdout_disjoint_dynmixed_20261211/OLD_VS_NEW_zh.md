# 干净 heldout 重评：新旧对照

旧 repl64 heldout 与固定池训练共用 16 个 query（query 级污染），KL 降幅虚高；下列三个新集合的题目均未参与训练，**结论以干净集为准**，旧数字只作历史对照。

## 干净性自检

- restdisjoint16 16 题 vs 训练 16 题文本重叠 = 0（训练 16 题本身 ⊂ OPD-5120，建题时已按 prompt-key 全量禁用，见 queries1 日志）
- bench-student：aime24/25+amc23 评测题，与 DAPO 训练题库不同源。
- bench-pool：16 题评测集题（建题时对 DAPO-Math-17k 全量 17,391 题文本 dedup，零重叠）。

## base 绝对 KL（分布偏移检查）

| 集合 | n_traj | n_pos | base RKL | base FKL |
|---|---:|---:|---:|---:|
| restdisjoint16 | 64 | 103774 | 0.399 | 0.472 |
| bench-student | — | 769027 | 0.415 | 0.490 |
| bench-pool | 64 | 70382 | 0.393 | 0.438 |

repl64 的 base 绝对 KL 为 RKL 0.356 / FKL 0.436；新集 base 绝对 KL 与之同量级 ⇒ 分布偏移不是主因，降幅差异主要来自去掉 query 污染。

## 主表：旧（repl64 污染）vs 新（干净集）KL 降幅

正 = 比 base 更接近 teacher。旧列 = 同一 checkpoint 在 repl64 （污染）上的历史数字。

| arm | step | repl64 ΔRKL | rest16 ΔRKL | bench ΔRKL | repl64 ΔFKL | rest16 ΔFKL | bench ΔFKL | pool ΔRKL | pool ΔFKL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynmixed | 0200 | +45.3% | +28.6% | +29.5% | +44.9% | +29.4% | +29.0% | +24.4% | +22.1% |
| dynmixed_rev | 0200 | +40.0% | +22.9% | +24.1% | +60.7% | +48.5% | +47.8% | +18.7% | +44.4% |

## 两干净集互差（稳健性，|rest16 − bench| ≤ 3pp 视为稳健）

| arm | RKL 互差 | FKL 互差 | 判读 |
|---|---:|---:|---|
| dynmixed | 0.9pp | 0.4pp | 稳健 |
| dynmixed_rev | 1.2pp | 0.7pp | 稳健 |

## 大白话读法

- **dynmixed**：RKL +45.3%→+28.6%（虚高 +16.7pp）；FKL +44.9%→+29.4%（虚高 +15.5pp）。
- **dynmixed_rev**：RKL +40.0%→+22.9%（虚高 +17.1pp）；FKL +60.7%→+48.5%（虚高 +12.2pp）。
