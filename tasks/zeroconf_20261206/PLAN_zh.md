# zeroconf 两臂实验预案（2026-12-06 建档，待有卡执行）

## 一句话

在**严格零冲突位**（top-64 合力集内没有任何 RKL/FKL 反号 token，
`n_conflict==0`，520 位）上各训一臂 RKL、FKL，看两把尺子的分岔是否消失。

## 背景与"零冲突"的两个口径（重要）

12-05 报告 `outputs/logit_conflict_full_20261205/REPORT_zh.md` §3 的
"LL 88–92% 零冲突"用的是**非重位口径**（mass≤0.5，非重位 mass 中位
≈1.5e-7，押注意义上近零）。**严格零冲突**（n_conflict==0）全池只有
20.3%（3,851/18,963；LL 内 31.8%，LL|top1一致 45.8%、LL|top1不一致
13.4%）；64.6% 的位置是"有反号 token 但押注极小"的微冲突带。
本任务的 zeroconf_all / zeroconf_760 都用**严格口径**。

## 选位（`scripts/analysis/make_zeroconf_selection_20261206.py`，seed 20261206）

- `zeroconf_all`：3,851 位（旗标已在 `positions.npz`）
- `zeroconf_760`：目标按 `mass_hi_760` 逐（象限×top1一致×trained）构成
  匹配，但严格零位供给不足，只填到 **520**：
  HH 85/190（零位仅 131 个）、HL 55/190（仅 170）、LH 190/190、
  LL 190/190——零冲突位天然集中在 LH/LL 低熵象限，这是现象不是缺陷
- 排除了 `mass_hi_760`/`mass_lo_760` 的位（跨组对比保持干净）
- 对照组基数：zeroconf_760 base total 2.86 / lo760 2.50 / hi760 4.25

## 开跑前必读：事后分析已给出强先验（无需 GPU 的部分）

用 `mass_select_20261205` lo 臂评测（同位配对）按严格零/微冲突分层：

| 子集 | n | Δdrkl | Δdfkl | Δtotal (fkl−rkl) |
|---|---:|---:|---:|---:|
| LO∩严格零 | 247 | +0.043 | +0.289 | **+0.331** |
| LO∩微冲突 | 513 | +0.058 | +0.228 | +0.285 |
| HI 重位 | 760 | +0.135 | +0.676 | +0.811 |

**严格零位上 FKL 局部优势一点没缩（+0.33 ≈ 微冲突 +0.29）**：
RKL/FKL 分岔不来自冲突本身，冲突只随 base KL 放大效应量。
因此本实验的预期读数是 **~+0.3 而非 ~0**；仍值得跑的理由：
(1) 干净专用集确认（非事后分层）；(2) zeroconf 臂的 pool/heldout/
teacher 迁移曲线补全（训练"完全无冲突位"是否有特异迁移）。若只为
回答"分岔是否消失"，可以不跑。

## 判读预案

- zeroconf 配对 dtotal ≈ +0.3 ⇒ 证实分岔与冲突无关；"冲突"构造降级为
  纯观测量（连避坑都只反映 base KL 大小），报告措辞改为
  "效应量尺度因子"
- ≈ 0（<0.1）⇒ +0.3 由微冲突 token 承载（与事后分层矛盾，需查原因：
  n=247 子集与专用 520 位构成差 LH/LL vs 全象限）
- 迁移层面按 12-05 mass 定论预期平（hi≈lo 已证，zero 大概率≈hi≈lo）

## 开跑清单（有卡时）

1. **磁盘**：数据盘仅剩 5.9G，两臂 ~6.6G 放不下。删
   `outputs/mass_select_20261205/{mass_hi_rkl,mass_hi_fkl,mass_lo_fkl}/train`
   三个权重（各 ~3.3G；评测产物已齐、分析已出，需用户确认）+
   overlay 的 `mass_lo_rkl`（2.5G 可用，不够则一并删）。清单留
   `outputs/logs/zeroconf_20261206/deleted_weights_manifest_*.txt`
2. **先写分析器** `scripts/analysis/analyze_zeroconf_20261206.py`
   （CPU-only，仿 `analyze_mass_select_20261205.py`：本任务内
   fkl−rkl 同位配对 + 跨任务 join mass_select 的 per_arm npz 做
   hi/lo/zero 三组对比；QUEUE 本身不含分析步骤）
3. 启动：`bash tasks/zeroconf_20261206/run_train_eval.sh`
   （两臂 ~2.5h + 逐臂 5 项评测 ~1.5h ≈ 4h；日志
   `outputs/logs/zeroconf_20261206/`；完成标志
   `outputs/zeroconf_20261206/QUEUE_DONE`）
4. 自动关机脚本可选（仿
   `auto_shutdown_after_mass_select_20261205.sh`，改路径与校验清单）
5. 跑完：读分析器报告，核对判读预案，写
   `outputs/zeroconf_20261206/REPORT_zh.md`

## 文件清单

- `positions.npz`：全池 86,803 + `zeroconf_all`/`zeroconf_760`/
  `heavy_all`(2,862)/`mass_ps_probe`/`n_conflict_probe`
- `config.json`：ZC-RKL / ZC-FKL 两臂（flag=zeroconf_760）
- `run_train_eval.sh`：mass_select 同管线，ARMS 已改两臂
- `selection_summary.json`：选位构成与填充明细
- 数据同 mass_select（pool_positions.npz / selected_64.json /
  selected_repl_64.json 已复制）
