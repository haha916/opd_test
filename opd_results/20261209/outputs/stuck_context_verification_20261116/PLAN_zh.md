# stuck vs twin 可修复性验证计划（2026-11-16）

## 背景

- **stuck**：RKL1≥1 且 full-RKL 500 步相对降幅<10%，1,962 个（2.26%）。base 时 `p_S(教师 top1)=s0=0.092`、`H_S=0.804`、same top1 7.6%、教师 top1 覆盖 53.5%。
- **global twin**：每个 stuck 在 11 个 step1 分布特征上的最近 repairable（k=1），1,063 个唯一位置。逐对特征几乎一致（|Δs0| 中位 0.004、|ΔcovT| 0.016、|ΔH_S| 0.059），但 96.4% 在不同轨迹；前 1 token 完全相同只有 3.7%，同轨迹隐状态余弦 0.664 vs 跨轨迹 0.196（随机 0.179）。
- **stuck+twin 200 步**：选中集合 RKL 2.554→2.074（−18.8%），其中 twin 贡献 78.3%、stuck 只贡献 17.4%；exact checkpoint 里 twin mismatch 降 42.9%、stuck mismatch 只降 5.4%。评测 macro 31.67%/pass 47.78%，高于 base（20.49%/33.06%），低于全位置 200（34.58%/55.56%）。
- **partial-cov**：3,250 个“KL 已降≥50% 但教师 >1% 集合仍未全覆盖”的位置，base `s0=0.308`、`H_S=1.215`；200 步 RKL 后 RKL 2.214→0.987，macro 36.81% 超过全位置 200。
- 局部 RKL 梯度对教师 top1 的权重 ∝ `p_S(教师 top1)`，可以解释 PC（热目标）比 stuck（冷目标）好修；但**不能解释**同为匹配分布的 twin 为什么能修、stuck 不能（逐对 Δs0≈0.003，Δs0 与 Δrel 的相关性≈0.03）。

## 假设

- **H1（上下文）**：如果给 stuck 配上**上下文更相似**的 repairable twin（base 隐状态余弦高、尽量同轨迹），训练后 stuck 本身会动得更多；否则上下文不是主因。
- **H2（损失几何/冷目标）**：RKL 对教师 top1 的梯度被 p_S 压小；在 stuck 上用 **dynamic FKL**（教师 >1% 未覆盖处用 FKL，其余 RKL）应比 RKL 更能推动 stuck 的覆盖/KL。
- **H3（优化/参数几何）**：如果 same-context twin 和 dynamic FKL 都不能让 stuck 动，说明 stuck 处在参数空间的局部极小/锁定方向；窄 mask 的性能提升来自 twin + spillover，而不是 stuck 被修复。

## 实验设计

所有臂：base Qwen3-1.7B，教师 Qwen3-4B-Instruct-2507，200 步，lr 1e-6，bs 64，seed 0，AdamW，wd 0.01，clip 1.0；保存 `step_0200`；评测 aime24/aime25/amc23（n=4，32k，非 thinking，base tokenizer）；评测成功后做逐位置 CPU 分析并删除权重。

### 1. CPU 观察（不占 GPU）

- 用 base 模型记录 `stuck ∪ repairable` 在每位置的 lm_head 输入隐状态。
- 构造 context 特征：同轨迹、序列距离、隐状态余弦、前一个 token 是否相同/同类别、相对位置差。
- 拟合 repair 预测器：`repair = rel_drop ≥ 50%`，比较“分布特征”和“分布+context”的 AUC（按轨迹分组交叉验证），看 context 是否带来增量解释。

### 2. Arm CT：context twin + stuck（RKL）

- 候选：4,555 个 repairable。
- 对每个 stuck，在 11 维分布距离 ≤ 全局 k=1 NN 的 p95（**1.847**）的候选里，选 **base 隐状态余弦最高** 的 repairable；没有候选时回退到全局 11 维最近邻（标记 fallback）。
- **已构造结果**：
  - 1,076 个唯一 context twin；merged **3,038** 个位置。
  - fallback 99 个（5.0%）。
  - 同轨迹比例 **9.5%**（global twin 3.6%）。
  - 隐状态余弦中位 **0.723**（mean 0.641）；1,565/1,962 个 stuck 的 context twin 余弦 >0.5（global twin 只有 541）。
  - 分布距离中位 **1.592**（global twin 0.947，caliper 1.847）——context 更近，但分布匹配更松。
- **口径**：这是“隐状态上下文 twin”，不是严格的同轨迹 twin；CT vs global twin 的对比同时改变了 context 和 distribution distance，需要在结果里报告这一 trade-off。SR（stuck-only）和 SF（stuck dynamic FKL）用来三角验证。
- mask = stuck ∪ 唯一 context twin（`context_merged`）。
- 200 步 **RKL**；评测；逐位置分析 stuck vs context twin。
- 对比：global twin 臂（已跑，31.67%）和 stuck-only 臂。

### 3. Arm SR：stuck-only（RKL，对照）

- mask = `stuck`（1,962 个），200 步 RKL；评测；逐位置分析。
- 作用：隔离“只训练 stuck 本身”能移动多少；之前用户不想做，但这是解释 CT/GT 的必要对照。若不想跑可在队列启动前取消。

### 4. Arm SF：stuck + dynamic FKL（冷目标检验）

- mask = `stuck`（1,962 个），200 步 **dynamic FKL**：
  - 位置存在教师 token 的 `p_T>1%` 且 `p_S<1%` → FKL；
  - 否则 → RKL。
- 需要 `train_fixed_pool_position_mask_loss.py`（在原固定池训练器上加 `--loss {rkl,fkl,dynamic_fkl}`，默认 rkl，不影响其他队列）。
- 先跑 1 步 smoke；评测；逐位置分析 RKL、s0、教师覆盖、top1 对齐。
- 对比 SR：如果 SF 的 stuck 覆盖/KL 明显改善而 SR 不动，支持 H2。

## 队列

等 shape 臂最后一个 `outputs/shape_arms_20261116/eval/sharp_sharp/all_summary.json` 出现后开始，顺序：

1. **CT**（context twin，RKL）
2. **SR**（stuck-only，RKL）
3. **SF**（stuck，dynamic FKL，先 1 步 smoke）

每个臂约 1h25 训练 + 55m 评测 + 3m CPU 逐位置分析，合计约 2h25；三个臂约 7–8h。预计 shape 臂 ~05:30 结束后开始，~13:00 完成。

产物：
- `outputs/stuck_context_verification_20261116/{context_twin,stuck_only,stuck_dynfkl}/`
- 评测：`.../eval/<arm>/all_summary.json`
- 逐位置：`.../<arm>/checkpoint_rkl/checkpoint_rkl.npz`、`checkpoint_logp/checkpoint_logp.npz`
- mask：`.../context_positions.npz`
- 日志：`outputs/logs/stuck_context_verification_20261116/`

## 判定标准

| 结果 | 支持 |
|---|---|
| CT 的 stuck RKL 降幅/覆盖明显 > global twin（17.4% 贡献；stuck mismatch +5.4%） | H1 上下文 |
| SR 也能让 stuck 明显下降（接近 CT/GT） | “twin 不是必要，之前是 twin 主导了平均” |
| SF 让 stuck 的覆盖/s0/RKL 明显改善，SR/CT 不动 | H2 冷目标/损失几何 |
| CT、SR、SF 都不能让 stuck 明显动 | H3 优化/参数几何；benchmark 提升是 spillover |

## 结果（2026-11-17，全部完成）

| 臂 | macro acc | macro pass | stuck RKL1→200 | stuck s0 | stuck top1 覆盖 | stuck 全覆盖 | stuck 未覆盖质量 | H_S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 20.49% | 33.06% | — | 0.092 | 0.535 | 0.244 | 0.424 | 0.804 |
| GT（global twin，已跑） | 31.67% | 47.78% | 2.486→2.362（−5.0%） | 0.103 | 0.640 | 0.320 | 0.338 | 0.918 |
| CT（context twin） | 31.18% | 42.50% | 2.486→2.332（−6.2%） | 0.110 | 0.645 | 0.326 | 0.332 | 0.915 |
| SR（stuck-only RKL） | **20.28%** | 34.72% | 2.486→2.087（**−16.0%**） | 0.150 | 0.619 | 0.318 | 0.350 | 0.929 |
| SF（stuck + dynamic FKL） | **24.93%** | 39.72% | 2.486→2.250（−9.5%） | 0.124 | **0.762** | **0.440** | **0.227** | **1.175** |

- **H1（上下文）不成立**：CT 的 context twin 隐状态余弦 0.72（global twin 0.17），但 stuck 只降 6.2%（GT 5.0%），覆盖率 +0.005，benchmark 31.18 反而略低于 GT 31.67。上下文匹配没有带来可测的额外修复。
- **H2（冷目标/损失）部分成立**：SF 的 dynamic FKL 把 stuck 的 top1 覆盖从 0.535 提到 **0.762**、全覆盖 0.244→**0.440**、未覆盖质量 0.424→**0.227**，benchmark 24.93 > SR 20.28；但 stuck RKL 只降 9.5%（少于 SR 16.0%）。FKL 更能“覆盖”，RKL 更能“对齐/收尖”。
- **H3（优化/参数几何）在能力层面成立**：SR 把 stuck RKL 降了 16%、s0 0.150、same top1 15.5%，但 benchmark 仍是 base 水平（20.28）；SF 覆盖最好也只到 24.93%。窄 mask 只修 stuck 不能恢复全位置能力；partial-cov 的 36.81% 来自它选中的“热、多峰、残余缺口”位置集合和 spillover，不是“修好了 stuck”。
- 之前 GT 臂的 benchmark 31.67% 主要来自 twin + spillover；stuck 本身只降 5%，虽然覆盖率因 spillover 从 0.535 提到 0.640。

## 风险与 caveat

- 位置选择使用同一批 64 条轨迹的 step500 结果（事后选择），不是独立泛化。
- context twin 可能很稀少；若同轨迹候选几乎没有，CT 实际是“隐状态余弦 twin”，需要在结果里报告同轨迹比例。
- dynamic FKL 训练器是新改的代码，队列开头做 1 步 smoke；失败则停在 SF，不影响 CT/SR。
- 单次评测 n=4，macro 差异 2pp 在噪声内；重点看逐位置 stuck 的 RKL/覆盖，而不是只看 benchmark。
- 所有臂评测成功后删除 `step_0200` 权重，保留 mask/config/metrics/eval/逐位置分析。
