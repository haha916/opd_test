# 待办任务

## 2026-12-09 · 🟡 已建包待有卡执行：题目不同的 heldout（DAPO 新题 + 评测集题目）

**动机**（用户 12-09）：heldout repl64 与训练池**题目相同**（同 16 query、仅换
轨迹、overlap=0），只能证明"同题跨轨迹"；"跨题目"目前只有 teacher 域一格，
且与换生成器/换分布纠缠。补两格干净读数：
- `dapo_newq`：**16 道新 DAPO 题**（排除训练 16 题的 prompt_index/source_index，
  选位 seed 20261209，已定：prompt_index [4,34,39,40,46,54,62,78,90,93,100,104,
  108,112,115,123]，source_index 与训练零交集）× 每题 4 条 = 64 条学生 rollout；
- `evalset`：**aime24(30)+aime25(30)+amc23(40)=100 题** × 每题 2 条 = 200 条，
  prompt 模板与 eval_ckpt_bench 同（enable_thinking=False）。
评测矩阵补全：pool 同题同轨迹 / repl64 同题换轨迹 / **dapo_newq 同分布换题
换轨迹（新）/ evalset 换题库换轨迹（新）** / teacher 域换题换生成器换分布。

**已完成（本机无卡可做）**：`tasks/heldout_newq_20261209/`
- `select_new_questions.py` 已跑（CPU）：questions_newq.json + questions_evalset.json
  落盘，prompt 模板抽查一致（dapo_newq 逐位复用训练池 prompt_ids）；
- `scripts/analysis/gen_newq_heldout_rollouts.py`：GPU 生成（vLLM，协议同
  训练池），输出行兼容 `eval_holdout_position_kl.py`（--data/--selected 直用）；
- `run_gen_eval.sh`：选位→生成→逐臂逐位评测→分析（幂等，GEN_DONE/EVAL_DONE/
  QUEUE_DONE 标记，缺权重的臂自动 SKIP 不阻塞）；`analyze_newq_heldout.py`
  （CPU，从 npz 出总体+ht/top1match/bench 分层表，写 eval/REPORT_zh.md）；
- `PLAN_zh.md`：判读预案 + **跨镜像路径切换表**（BASE_MODEL/TEACHER_PATH/
  DAPO_PARQUET/EVAL_DATA_DIR/PROMPTS_PKL 均可用环境变量覆盖）+ ARMS 按镜像
  切换示例（本镜像只剩 dynmixed×2 + zeroconf_ext×2 四个权重；joint4/bal_quad/
  mixed 等备份在另一镜像，缺省 ARMS 只含本镜像四个）。

**待办（切有卡镜像）**：①生成两组 rollouts（~264 条，预计 <1h）；②逐臂评测
（先本镜像 4 臂，再在备份镜像跑 ARMS=joint4 8 臂等）；③读
`tasks/heldout_newq_20261209/eval/REPORT_zh.md`，核对判读预案三分支。

## 2026-12-08 · 🔵 运行中：全池动态 FKL/RKL 分配（正向 + 反向对照，200 步，自动关机）

**设计（用户 12-08）**：全池 86,803 位，每步用训练前向的闭式判据动态判“重位”：
token 冲突 ⟺ `0 < log(ps/pt) < RKL(该位置) − margin`（aF=ps−pt、aR=ps(lr−RKL)，
即 `|aR|/ps > margin`）；位置 mass = 冲突 token 的 ps 之和；mass>0.5 → 重位。
- `dynmixed`：重位→FKL，其余→RKL；
- `dynmixed_rev`：重位→RKL，其余→FKL（反向对照）。
- 默认 margin=0.05、heavy-mass=0.5；base 校准：正向 FKL 位 3.1%、反向 96.9%；
  margin=0 时与 12-05 top-64 mass 定义几乎完全一致（相关 1.0、重位 13.3%）。
- 实现：`--loss dyn_mixed` 内联在 loss chunk 中（无额外前向），config 记录
  dyn_heavy_mass/dyn_margin/dyn_reverse；每 5 步日志打印 fkl_pos 比例。

**跑批**：`tasks/dynmixed_20261208/run_train_eval.sh`（两臂 × 200 步，lr 3e-6
bs 64 seed 0，**保存两臂权重**）；评测只用位置 KL（pool / 学生 heldout /
teacher 轨迹；**不跑 aime 等生成评测**）；merge + 分析器
`analyze_dynmixed_20261208.py`（正向/反向各自三域分层 + 反向−正向配对）。
看门狗 `auto_shutdown_after_dynmixed.sh`：校验两臂 checkpoint + 全部评测产物
+ 无失败标记后 `/usr/bin/shutdown -h now`（默认 MAX_WAIT=12h，失败不关机）。

**预计**：~4 小时（每臂 ~90min 训练 + ~26min 评测）。产物
`outputs/dynmixed_20261208/`，报告 `analysis/REPORT_zh.md`。

---

## 2026-12-07 · ✅ 完成：短步数重冲突位实验（mass_hi_760 × RKL/FKL × 5 步）

**动机**（用户 12-07）：FKL 与 RKL 的最优解一致（都指向 teacher），小步数下
两臂应同向移动；seesaw/伤害应是较晚才出现的有限步效应。用重冲突位
（mass_hi_760，与 12-05 的 200 步臂同位置同协议）分别训 RKL/FKL **5 步**
（原定 50 步，用户 21:0x 改为 5 步），在 **1/2/5** 存 checkpoint，逐点测
pool + heldout（teacher 通道只测 s5），定位分岔起点。

**实现**：
- 跑批 `tasks/shortstep_conflict_20261207/run_train_eval.sh`：2 臂 × 5 步
  （lr 3e-6 bs 64 seed 0），保存 step_0001/0002/0005；每点 pool
  （86803 位）+ holdout_pos（122159 位）评测，teacher_pos 只测 s5；
  分析器 `scripts/analysis/analyze_shortstep_conflict_20261207.py`
  （**已用 mass_select per-arm npz 改名端到端冒烟，复现训练位配对
  +0.8112、heldout +0.0453**）。
- 产物：`outputs/shortstep_conflict_20261207/`，报告 `analysis/REPORT_zh.md`。

**目标修正（用户 12-07 21:4x）**：要看的不是"FKL 臂和 RKL 臂是否相同"，
而是**重位 vs 非重位的选位效果**；因为 FKL/RKL 理论最优一致，长步数比较
的是各自的路径效应（会淹没选位差异），所以要在少步数的"蜜月期"比较
选位。评估按**四域 × 两通道**拆开（重点是 FKL 臂的 RKL 变差）：

| 域 | 含义 |
|---|---|
| pool_trained | 本次实际训练的位置（hi 或 lo 的 760 位） |
| pool_other | 同 64 条训练轨迹上未参与训练的位置 |
| heldout_student | 学生生成的 held-out 轨迹（selected_repl_64，122,159 位） |
| heldout_teacher | 教师生成的 benchmark 轨迹（s1/s2/s5 全测，用户 12-07 要求） |

**已完成：重位（mass_hi_760）两臂 1/2/5 步 + 四域报告**
（`outputs/shortstep_conflict_20261207/analysis/REPORT_zh.md`）。关键读数：

- **FKL 臂的 RKL 变差集中在教师轨迹域**：s5 `heldout_teacher` Δrkl =
  −0.0048、80.8% 位变差；同轨迹非训练位 +0.0014、学生 heldout +0.0013
  （均值仍正）。到 200 步教师域放大为 −0.0171。
- 其余三域两通道均值都为正；RKL 臂的 FKL 通道在所有域均值正、但
  变差占比 47–61%（幅度很小，mean +0.0001…+0.028）。
- 附带观察（不是主目标）：两臂的通道分工从第 1 步就存在，配对差随
  步数线性增长——同最优解不意味着短步等效。

**✅ 完成（12-08 00:20）：非重位对照 + teacher 1/2/5 全测**

产物：`outputs/shortstep_conflict_20261207/analysis/`（重位，520 行：40 总体
+ 364 分层）、`outputs/shortstep_loconflict_20261207/analysis/`（非重位，520 行）、
`COMPARE_hi_vs_lo_zh.md`（589 行，576 条配对读数）+ 三份 CSV。

**主结果（s5，d = Δ_hi − Δ_lo，正 = 重位更好）**：
- 局部：各臂在自己训练的位上改善远大于对方臂（RKL 臂：hi 位 Δrkl
  +0.099 vs lo 臂同位置 +0.032，d +0.067；FKL 臂：hi 位 Δfkl +0.345 vs
  +0.269，d +0.076）——选位决定局部效应，符合预期；
- 迁移：差异很小。RKL 臂重位略好于非重位：heldout_student Δrkl
  d +0.00176±0.00027（好比例 67.4% vs 66.9%），heldout_teacher
  +0.00309±0.00005（好比例 79.0% vs 73.8%）；代价是 FKL 通道略差
  （teacher d_fkl −0.00134）。FKL 臂的迁移几乎无选位差异
  （heldout student d_fkl +0.0015、teacher d_rkl −0.00014）。
- **伤害通道与选位无关**：FKL 臂的 teacher 域 RKL 伤害 hi −0.00484 vs
  lo −0.00469（d −0.00014），两者都是 19.2%/80.8% 好/差；按 ht 分层
  同样几乎逐格重合，伤害集中在 teacher 低熵段（ht<0.5：−0.0101～−0.0063，
  90% 位变差），高熵段转正。**方向决定伤害，选位不改变它。**
- 结论：5 步蜜月期同样看不到"重位优于非重位"的实质迁移优势；200 步的
  结论在短步数下成立，且伤害与选位解耦。

旧表（仅训练位，供对照）：

| arm | step | Δrkl | Δfkl | FKL 变差占比 |
|---|---|---|---|---|
| rkl | 1 | +0.0251 | +0.0056 | 45.5% |
| rkl | 5 | +0.0989 | +0.0279 | 47.1% |
| fkl | 1 | +0.0038 | +0.0771 | 19.1% |
| fkl | 5 | +0.0172 | +0.3451 | 5.1% |

（旧表只含训练位，四域完整报告见上。）

**与主目标的关系**：主目标是"重位 vs 非重位选位"的短步比较，等 lo 对照
跑完按域配对出数。上表两臂差异只是口径说明——同一位置集上 RKL/FKL 的
通道分工从第 1 步就存在，所以**比较选位时必须固定 loss**（hi_rkl vs
lo_rkl、hi_fkl vs lo_fkl），不能把两臂混在一起比。

---

## 2026-12-07 · 🟡 暂停：动态零冲突 mask 实验（100 步 × RKL/FKL × 静态/动态 4 臂）

**动机**（12-07 追问链）：只训零冲突位 + FKL 时，teacher 轨迹 LL 层 RKL 上升
（−0.034）；两个候选原因 —— (a) loss 内禀跷跷板（mass-covering 稀释集中度），
(b) 静态 mask 训到后段在"已长出新冲突"的位上继续推（600 步时 1/5 位已非零
冲突，创生探针实测）。本实验分离 (a)/(b)：**mask 每 10 步刷新一次，把当前
落在冲突带的位从训练集里剔除**。若动态臂伤害消失 ⇒ (b) 主导；无差别 ⇒ (a)
内禀。100 步是探路规模。

**实现（已完成，CPU 侧校验过）**：
- 训练器 `train_fixed_pool_position_mask_loss.py` 新增 `--zc-refresh N`
  （0=静态，默认不变）+ `--zc-topk 64`：每 N 步对当前激活位做 no-grad
  全池扫描（`zc_scan`，闭环梯度 aF/aR，与探针同口径、机器精度校验过的
  代数），冲突位从 mask 剔除（**只缩不换**，v1）；快照 +
  `mask_history/refresh_log.jsonl`（base 扫描 sanity：预期 conflicted≈0，
  若大量非零 = 数值口径错位，立即停）；激活数跌破扫描数 50% 告警。
  扫描成本 ~15s/次 × 11 次/臂，占训练 <5%。
- 跑批 `tasks/zc_dynmask_20261207/run_train_eval.sh`：4 臂
  zcst_rkl/zcst_fkl（静态对照，**兼作 600 步静态臂的前 100 步锚**）+
  zcdyn_rkl/zcdyn_fkl（refresh=10）；100 步 lr 3e-6 bs 64 seed 0；候选
  = `tasks/zeroconf_20261206/positions.npz:zeroconf_760`（520 位）；
  逐臂 5 项评测 + merge + 分析器（队列内含，non-blocking）+ QUEUE_DONE。
  **GPU 预检已内置（无卡模式会拒跑）**。
- 分析器 `analyze_zc_dynmask_20261207.py`（CPU）：各臂 Δ + 动态−静态
  配对差（bootstrap/大集正态近似）+ mask 收缩轨迹。**已用 12-06 zeroconf
  两臂评测 npz 端到端冒烟通过，数字与既有报告逐位一致**
  （pool Δtotal 0.2507/0.3037、teacher −0.0122/+0.0367 复现）。

**运行清单（切换有卡模式后）**：
1. GPU 冒烟（~5 分钟）：`$PY -I scripts/analysis/train_fixed_pool_position_mask_loss.py --positions-npz tasks/zeroconf_20261206/positions.npz --flag zeroconf_760 --loss fkl --zc-refresh 1 --steps 2 --save-steps "" --out-dir /tmp/zc_smoke`
   —— 必须看到 `conflicted_at_base≈0` 和两条 `zc refresh @step` 行；
2. `bash tasks/zc_dynmask_20261207/run_train_eval.sh`（4 臂 ~3–4h；
   磁盘需 ~13G 权重，跑前查 `df -h`，不够先删 traj_run_sumrf step_0200）；
   **2026-12-07 19:2x 已完成：删 traj_run_sumrf step_{0050..0200}（13G），
   空闲 8.3G→18G，记录在 /root/autodl-tmp/weights_removed_manifest_20261207.txt**；
3. 可选挂自动关机看门狗（仿 auto_shutdown_after_zeroconf 模式，QUEUE_DONE
   + 产物齐全才关机）；跑完读 `outputs/zc_dynmask_20261207/dyn_analysis/REPORT_zh.md`。

**判读预案**：
- 动态 ≈ 静态（各通道配对差 ≈0）⇒ FKL→RKL 伤害是 loss 内禀跷跷板，
  静态 mask 不是原因；"冲突创生影响训练"线索关闭；
- 动态 own-channel 收益低于静态 ⇒ 新冲突位反而是有用训练信号（连接
  mass-select"重位=高价值目标"线）；
- 动态 teacher-HARM 减小、own 收益保持 ⇒ (b) 成立，动态零冲突在训练
  意义上为真，后续实验改用动态 mask；
- mask 收缩曲线本身是读数：100 步时 FKL/RKL 各刷掉多少位（对照 600 步
  创生率 21.5%/18.5%）。

**边界**：单 seed、100 步探路、只缩不换（mask 缩小使每位有效更新强度
不变，但训练集变小）；刷新粒度 10 步（更细粒度留待 v2）；扫描用闭环
梯度（与探针同代数、autograd 校验过），非逐位重跑探针。

### 2026-12-07 19:15–19:35 冒烟拦下的问题（重要，改变实验口径）

首次冒烟 `conflicted_at_base=100/520`（预期 0）→ 按清单"立即停"排查，
结论：**原始符号判据在近简并 token 上是 bf16 噪声决定的**，不是探针
算错、也不是训练器索引错（逐位核对：p 对齐正确，cos_fn 与 CSV 稳合）。
- 证据链：训练器式前向 vs 探针式前向逐位 lps 差可达 6e-2；探针 CSV 与
  重算的 rkl 差 10–30% 但 cos_fn 一致 → 前向实现（batch/长度）噪声；
  108 个 base"冲突"中位 minforce/force_top=1e-4、|aF|/ps 中位 0.16，
  即多数是 ps≈pt 近简并 token 的符号抖动。
- 稳健化：`zc_conflict_rows` 新增门槛 `--zc-minforce-frac 0.05`
  （min(|aR|,|aF|) > 5%·force_top）+ `--zc-afr-frac 0.05`
  （|aF| > 5%·ps）；0/0 = 旧口径。冒烟复跑：**base 6/520（1.2%）**，
  step1 丢 8、step2 丢 3，不再按噪声侵蚀 mask。
- **口径校准（同一实现家族，520 位）**：

  | 判据 | base | zc_rkl@600 | zc_fkl@600 |
  |---|---|---|---|
  | 普通符号（旧） | 108 (20.8%) | 123 (23.7%) | 95 (18.3%) |
  | mf>5%·ftop & afr>5% | 4 (0.8%) | 25 (4.8%) | 3 (0.6%) |
  | mf>5%·ftop & afr>10% | 1 (0.2%) | 11 (2.1%) | 0 (0%) |

  ⇒ 12-06 "创生率 21.5%/18.5%" 大部分是判据噪声；**稳健判据下真实创生
  集中在 RKL 臂（~5%），FKL 臂 ≈底噪（0.6%）**——而 teacher 伤害出现在
  FKL 臂。故本实验的 (b) 假设先验已减弱，动态臂大概率≈静态臂；
  结果按判读预案第一行解释，但"对照 600 步 21.5%/18.5%"的读数作废，
  改与上表稳健口径对照。12-06 创生结论需要在稳健口径下重写（待办）。
- **2026-12-07 ~20:30 暂停**（用户决定先做短步数重冲突位实验）。
  zcst_rkl 已完成 100 步（`outputs/zc_dynmask_20261207/zcst_rkl/train/step_0100`
  已存），zcst_fkl 起步未完成；队列可原样续跑（脚本按 checkpoint 跳过）。


## 2026-12-07 · Colab 已就绪待执行：固定轨迹 400 步 RKL（长度增长观察）

**背景**：12-06 colab 100 步跑完（结果已自动推 opd_test
`f9ab8f4`：base + rkl 11 点，fkl 臂未见于 git）——**生成长度单调
增长**：amc23 平均 1384→8179（~6×，step_100 未饱和），aime24_boxed
1.0→0.82、amc23 截断率 0→6.9%；macro_acc 0.194→0.521 同步上升。

- **本轮**：RKL 单臂 400 步（参数/seed 与上轮一致 ⇒ 前 100 步复现上轮
  轨迹）；**前 100 步不评测不留快照**，step 100…380 每 20 步 + 400 共
  17 点（含 base）；每点打印得分+三基准平均长度（`len24/25/23=…`）。
- 已推 opd_test `7be1675`：`run_fixedtraj_curve400_20261207.sh`、
  `fixedtraj_curve400_cells.md`、push 脚本改按 RESULT_DIR 命名
  （`colab_results/fixedtraj_curve400_20261207/`）且每点评完即推。
- 执行：`scripts/colab/fixedtraj_curve400_cells.md` 三格（环境/token/
  一键），与上轮同；新 runtime 直接照抄，Colab secret 账号级仍有效。
- 工程：快照评完即删（训练期 16 快照 ~55G 峰值、预检不足报错，可缩
  SAVE_STEPS）；`.arm_done` 哨兵防 step_400 被删后误重训；训练前
  rm -rf 防陈旧快照混入。
- 跑完分析：长度线性涨/饱和/爆掉；精度跟到哪；与上轮拼接曲线。

## 2026-12-07 · GPU 空闲自动关机脚本已备好（**默认不运行，用户说用才用**）

`scripts/analysis/gpu_idle_shutdown_20261207.sh`：所有 GPU 连续 20 分钟
空闲（util<5% 且 mem<2GB，nvidia-smi 出错按忙处理不计入）→ 关机。
已单测 + 两路径实测（忙 70s 不触发 / 强制空闲正确到达关机点）。
**10:13 曾主动启动，用户随即纠正"我说使用的时候才使用"→ 已停
（PID 68808 killed），脚本保留备用。** 用户要启用时：
`nohup bash scripts/analysis/gpu_idle_shutdown_20261207.sh &>/dev/null &`
（日志 `outputs/logs/gpu_idle_watch.log`；开机自启 crontab 未装）。

## 2026-12-06 · ✅ 完成：Colab 固定轨迹 100 步得分曲线（RKL/FKL 两臂）→ 长度增长发现

**目的**：固定 64 轨迹（`multiquery_fixed_20261109`，`--all-positions`）上
训 100 步（lr 3e-6、bs 64、seed 0，1.7B←4B-Instruct），每 10 步存快照，
base+step_010…step_100 共 11 点逐个 vLLM 打分（aime24/25/amc23，n=4，
32k，**T=1.0/top_p=1.0/top_k=-1**，non-thinking——11-18 colab 日志与
taopd/tide/tip_T1p1 同协议），看下游得分随训练步数的曲线。

- 已推 opd_test `a09d002`：`colab_data/multiquery_fixed_20261109/`
  （teacher_logp.jsonl 41MB + selected_64.json）、
  `scripts/colab/run_fixedtraj_curve_20261206.sh`、
  `scripts/colab/fixedtraj_curve_cells.md`、
  `scripts/colab/push_fixedtraj_results.sh`（结果推回 git）、trainer
  FA2→SDPA 回退。
- **用户要求不落 Drive、notebook 直显**：产物全在 VM
  `/content/outputs/fixedtraj_curve_20261206/`，每点评完打印一行
  `[curve] <arm> <tag> macro=… aime24=… aime25=… amc23=…`，每臂结束
  打印累计表。
- **结果自动推回 opd_test**：cells 有 token 格（Colab secret
  GITHUB_TOKEN 或 getpass）；base 评完+每臂跑完自动 commit+push 到
  `colab_results/fixedtraj_curve_20261206/`（只推 summaries/curve/
  metrics/log 尾，不推逐样本 jsonl）；已 mock 仓库测试通过。runtime
  删了已完成臂仍在 git 上。
- 执行入口：`scripts/colab/fixedtraj_curve_cells.md`（Cell 0 环境 →
  Cell 1 一键）；同 VM 内断点跳过；`ARMS="fkl"` 可单臂。
- 产出：`eval/{rkl,fkl}/curve.csv`
  （`tag,macro_acc,aime24_acc,aime25_acc,amc23_acc,…`）+ metrics.jsonl +
  全部日志；跑完把曲线数字抄回来出正式报告。
- 注意：opd_test 与本地仓库历史无关（merge-base 空），同步必须走
  worktree 覆盖（见记忆 colab-task-workflow）。

## 2026-12-06 · 🔄 进行中：zeroconf 加训动力学 v2 + 冲突创生探针（21:06 启动）

**三问**：①zc_rkl"零 FKL 伤害"是否随训练变久保持；②zc_fkl 的 RKL
伤害何时/在哪长出来；③**用户假设：静态零冲突 ≠ 动态零冲突——FKL
训练会把零冲突位变成有冲突位而 RKL 不会**（21:05 起新增，直接用
12-05 冲突探针跑训练后 checkpoint 检验）。

**v2 协议（v1 分段链在 seg2 崩溃后重写）**：v1 bug = seg1 评测完即删
权重而 seg2 要拿它当 init（20:54 崩，QUEUE_FAIL_EXT，seg1 的 cum300
evals 作废删除，manifest 有记录）。v2 = **每臂从 BASE 单次连训 600 步**
（同 seed/lr/bs/data，saves at 300/400/500+final 600，共 5 档峰值
16.5G，fkl_0200 已删腾盘），训完逐档评测（pool/heldout_pos/teacher_pos）
删非终档。dynamics 表的 s200 锚点仍用原 200 步合并评测（同协议）。
- 事故二修复记录：v2.1（09:46）修 `step_300`→`step_0300` 路径补零 +
  清理段加守卫；rkl 600 步训练完好，四档评测 09:46–10:45 完成。
- **事故三（12-07 14:41）**：fkl 600 步训练在**最终档保存时磁盘写满**
  （ENOSPC；我的磁盘预算算错，300/400/500 三档完好、step_0600 只写了
  8KB）。QUEUE_FAIL_EXT → 看护未关机（正确）。**恢复 v3**
  （`run_fkl_recover.sh`，15:02 启动）：评测+删 300/400 → 用 step_0500
  续 100 步生成 cum600（mv 改名零拷贝入 run1/step_0600，口径注记：
  fkl 终档 = s500+100 步续训，Adam 重初始化一次）→ 评测 500/600 →
  DONE。rkl 臂全程完好（连续 600 步 + 四档评测）。看护已重挂。
  新 ETA：fkl 恢复完成 ~16:50 → 探针 ~18:05 → **关机 ~18:10**。
- **冲突创生探针**（③的检验，探针脚本加 `--spec zcflags`，已
  check-spec 通过）：两个 600 步终档 × 2,540 位（zc760/hi760/lo760/
  ll500，全在 12-05 base 探针覆盖内），对比 base 的逐位
  n_conflict/mass → `outputs/conflict_creation_20261206/REPORT_zh.md`
  （create_rate = base 零冲突位训后出现反号 token 比例）。
  判读：fkl 臂 create_rate 显著高于 rkl 臂 ⇒ 假设成立。
- **CPU 快检（21:00，假设的落点修正）**：zc_fkl 在自己 520 位
  Δrkl +0.66（局部无伤害）、pool 全体含 LL 也全线改善（LL +0.459）
  ——**分布内找不到任何 RKL 伤害，伤害只在 teacher 轨迹（分布外）
  的 LL 层**。所以"zc 被转成冲突"若成立，新增冲突应在分布内可测；
  探针直接数。

## 2026-12-06 · ✅ 完成：zeroconf 两臂（严格零冲突位 RKL vs FKL）

19:02 QUEUE_DONE（merge rc=0），门卫 DRY_RUN 跑完分析器未关机
（用户要求）。报告 `outputs/zeroconf_20261206/zeroconf_analysis/
REPORT_zh.md`（含正式判读）。头条数字已逐位独立核验。

**定论**：
1. **RKL/FKL 分岔不由冲突承载**：严格零位配对 fkl−rkl = +0.38
   （CI [0.23,0.44]，64.6% 位 fkl 占优）≈ 事后分层 +0.33，预案第一
   分支命中。三组尺度阶梯 HI +0.81（base 4.25，相对 0.19）>
   ZC +0.38（base 2.86，0.13）≈ LO +0.30（base 2.50，0.12）——冲突
   mass 只是效应量尺度因子。
2. **teacher 保真排序 zc > lo > hi（两组 loss 一致）**：zc_rkl 跷跷板
   几乎消失（Δfkl +0.0091 vs lo_rkl −0.0095 / hi_rkl −0.0139）。
   与 12-05 hi 臂略亏拼成完整梯度：训练位冲突越重，teacher 扰动越大。
   代价：heldout 上 zc 略差 4–6%（更"保守"）。
3. "冲突"构造最终定位 = 避坑旗标 + 尺度因子，非机制载体。

边界：单 seed、200 步、520 位（偏 LH/LL）；teacher 差绝对值小但
n=220 万位 p=0.000、两组 loss 同序。

（此前建档/执行记录：选位 seed 20261206、520 位构成 HH85/HL55/
LH190/LL190；权重清单 deleted_weights_manifest_20261206.txt；
分析器冒烟三 sanity 全过；队列 15:26→19:02。）

**目的**：在严格零冲突位（`n_conflict==0`，top-64 合力集内无反号 token，
520 位）上各训 RKL/FKL 一臂，验证 RKL/FKL 分岔是否由冲突承载。
任务目录 `tasks/zeroconf_20261206/`（PLAN_zh.md 有完整预案）。

- **"零冲突"双口径勘误**（已写进 12-05 探针报告 §3）：报告的
  "88–92% 零冲突" = 非重位口径（mass≤0.5，中位 ≈1.5e-7）；严格零
  （n_conflict==0）全池仅 20.3%，LL 内 31.8%；64.6% 是微冲突带
  （有反号 token 但押注极小）。旗标 `zeroconf_all`(3,851)/
  `zeroconf_760`(520)/`heavy_all`(2,862) 已存
  `tasks/zeroconf_20261206/positions.npz`。
- 选位（seed 20261206，`make_zeroconf_selection_20261206.py`）：按
  mass_hi_760 构成匹配，但严格零供给不足只填 520（HH 85/190、
  HL 55/190、LH/LL 满）——零冲突位天然集中在 LH/LL 低熵象限。
- **事后先验（无需 GPU，用 mass_select lo 臂评测分层）**：严格零子集
  fkl−rkl 配对 +0.331 ≈ 微冲突子集 +0.285（HI +0.811）⇒ 分岔不来自
  冲突，预期读数 ~+0.3 而非 ~0。若只为回答这一点可以不跑。
- 开跑清单：①删 mass_select 三臂权重释放 ~10G（数据盘仅剩 5.9G，
  两臂需 6.6G；评测产物已齐，**需用户确认**）；②先写
  `analyze_zeroconf_20261206.py`（仿 mass 分析器，QUEUE 不含分析步）；
  ③`bash tasks/zeroconf_20261206/run_train_eval.sh`（~4h，完成标志
  `outputs/zeroconf_20261206/QUEUE_DONE`）；④核对判读预案（在
  PLAN_zh.md），写 `outputs/zeroconf_20261206/REPORT_zh.md`。

## 2026-12-06 · ✅ 完成：重位与熵的关系统计（CPU，heavy_entropy/）

- `scripts/analysis/analyze_heavy_by_teacher_entropy.py` →
  `outputs/logit_conflict_full_20261205/heavy_entropy/`（逐位 join 表
  + 10 张 csv）。
- **重位跟熵走、不跟 KL 大小走**：Spearman(ht,mass)=0.49、(hs,mass)=0.53；
  重位指示子与 rkl1 相关 −0.05。重位 FKL 中位 1.41 vs 非重位 0.94
  （RKL 反而略低）＝老师铺得开的位。
- ht>0.8 重位率 22.1%（vs 8.4%）；71% 重位在 ht>0.8；ht>0.8 内
  top1 一致层 32.7% vs 不一致 15.5%。
- **学生熵是放大器不是独立开关**（2×2 阈值 0.8）：仅学生高熵 9.2% vs
  基线 8.2%（+1pp 无效）；仅 teacher 高熵 19.0%；双高 23.8%；
  ht>0.8 内学生熵 0.8–1.5 层 29.9% vs <0.2 层 9.3%。两变量均倒 U：
  hs>3 塌到 2.5%。"LL 安全"应表述为"低熵才安全"。

## 2026-12-05 · ✅ 完成：mass 选位训练实验（23:01 QUEUE_DONE，随后自动关机）

**初步判读（待下次开机跑 `analyze_mass_select_20261205.py` 出正式报告）**：

- heldout repl64：FKL 臂 hi +47.3% vs lo +46.7%（平）；RKL 臂 hi +30.7% vs
  lo +30.2%（平）——**迁移层面质量效应 ≈ 0**
- teacher 轨迹：FKL 臂 +7.7% vs +7.6%（平）；RKL 臂 hi +5.7% vs lo +6.3%
  （lo 略优）——同上
- 方向效应清晰：FKL 臂改善 FKL（+7.6~7.7%）、RKL 臂改善 RKL（+5.7~6.3%），
  各自 KL 通道自洽
- **结论方向**：200 步 × 760 位规模下，"选重冲突位"没有比"同构成低位"
  更好的迁移收益；方向（FKL/RKL）比位置质量重要。pool 层逐位专化分析
  （hi 臂对 hi 位是否改善更多）等 mass_analysis 报告确认。
- 若 pool 专化也为零 ⇒ mass 选位假设在训练收益上不成立，冲突质量只宜
  用作"避坑"指标（避开大注对撞位）而非"选优"指标。

数据：`outputs/mass_select_20261205/eval/`（merge + per_arm 全 20 产物）；
关机前门卫会自动跑 `scripts/analysis/analyze_mass_select_20261205.py`
（已用 joint4 数据冒烟），产物 `outputs/mass_select_20261205/mass_analysis/`。
下次开机：读 mass_analysis/REPORT_zh.md，核对 hi/lo 在 hi 位上的专化差，
写 REPORT_zh.md 正式版。

动机：全量探针显示 LL 92% 安全但 8% 重位、冲突分布远比象限细——
LL 重位 68% 在 top1 **一致**侧（重位=学生的自信 top-1 本身被打架，
位置内最大冲突 token pS 中位 0.91），"按 top1 不一致筛 LL"只能抓 32% 重位。
**假设**：同象限构成下，重冲突位是更高价值的蒸馏目标。

- **选位**（`scripts/analysis/make_mass_selection_20261205.py`，seed 20261205，
  池=86,803，探针覆盖 18,963 位 rkl1>0.2）：
  - `mass_hi_760`：每象限 mass top-190（mass 下限 HH 0.74 / HL 0.54 /
    LH 0.90 / LL 0.97；构成 HH 79/111、HL 102+53trained/27+8、
    LH 55+5/127+3、LL 48/142，match=0/match=1）
  - `mass_lo_760`：mass<0.01，逐（象限×match×trained）与 hi 同构成抽样
- **四臂 2×2**（200 步、lr 3e-6、bs 64、seed 0，joint4 同管线同数据）：
  mass_hi_rkl / mass_hi_fkl / mass_lo_fkl / mass_lo_rkl
- 任务：`tasks/mass_select_20261205/`（positions.npz 加 mass_hi_760/
  mass_lo_760/mass_ps_probe 旗标；config.json quadrant=HI/LO 分组）；
  输出 `outputs/mass_select_20261205/`（mass_lo_rkl 权重走 overlay 软链）；
  日志 `outputs/logs/mass_select_20261205/`；完成标志 QUEUE_DONE。
- 15:35 启动（PID 12564）。预计 ~5–6h（4 臂训练+逐臂 5 项评测+merge）。
- **自动关机已布防**（用户要求）：`scripts/analysis/auto_shutdown_after_mass_select_20261205.sh`
  （PID 12986，日志 `outputs/logs/mass_select_20261205/auto_shutdown.log`）。
  硬门槛 = QUEUE_DONE + 4 臂权重 + 全部逐臂/合并评测 + 无失败标记，过了才关机；
  专属分析器 best-effort（崩了不阻断关机，评测 npz 可离线重跑分析）。
  门卫超时/队列崩溃时**不**关机。CHECK_ONLY=1 / DRY_RUN=1 可演练。
- 分析：跳过象限键控旧分析器；评测落地后写专属分析器——
  HI 内部 hi_fkl vs hi_rkl 同位方向配对、LO 内部同、hi vs lo 跨组
  （base KL 协变量/分层），读数 = 逐位 ΔKL（pool/heldout/teacher）。
- 磁盘：删除 mixed_3arm 四臂 step_0200（13.2GB，用户确认，清单
  `outputs/logs/mixed_loss_3arm_20261202/deleted_weights_manifest_20261205.txt`）。
- 判读预案：hi>lo 显著（尤其 hi 位置自身 KL 降幅 + 不伤害别处）⇒ mass
  选位成立；hi<lo ⇒ 重冲突位（自信 top-1 被打）反而不该练。

## 2026-12-05 · ✅ 已完成：logit 冲突探针全量重跑（12-05 挂卡当日完成）

**报告：`outputs/logit_conflict_full_20261205/REPORT_zh.md`**（含五问定论、
192 位版取代/确认清单）。逐 token 分析
`outputs/logit_conflict_full_20261205/per_token_analysis/`（用户追加的
逐 token 冲突需求，数据来自新探针 per_token.csv，无需 GPU）。

关键裁决（全部 rkl1>0.2 设计口径、四象限全量 18,963 位、121,181 行冲突
token）：

1. **LH|一致深偏离保持但去 trained 特异**：整层 t10 mass 0.327/0.249
   （trained/other），置换检验 p=0.178 ns；192 位"唯一深偏离层"表述作废。
2. **trained vs other = 构成差+噪声**（定论）；残留选位印记：HL|不一致|
   trained lr 中位 +2.1、RKL 主导 56%（配平程序挑位偏好，base 探针）。
3. **LL 双峰**：88–92% 零冲突 + 8–12% 重位（mass>0.5）；LL|不一致冲突
   62% RKL 主导、latex 占 27%。→ 按冲突质量筛位优于按象限筛位。
4. **HH 弥散冲突坐实**：中位 0.22–0.25、62–72% 位 mass>0.1；token 构成 =
   英文 45% + 中文 30%（`我们`/`尝试`）+ 格式 10%，数学内容 <8%。
5. **大赌注小力唯一模式**：mass_w 中位缩水 20–50×，"小赌注大力"全表 0%；
   尾部少数真对撞（`每个`、`，\n\n`、`0`、`$`，relforce≈0.47、两力比≈1）。
6. **反号条件零例外（定论级）**：121k 行 100% 满足 lr+1<c 且 pS>pT，
   top-64 内反向必然。学生自信且与老师一致 ⇒ 天然零冲突。

工程记录：批量左 padding 提速 ~50×（44s→0.8s/位）；param-cos backward 两度
OOM（最长序列 6k token），修复 = 逐参数成对累加 + OOM 兜底（该位 param cos
记空）+ 每 chunk empty_cache；legacy16 冒烟 192/192 复现、t10 差 ≤0.04。
p1_ll 因 p2_ll_all 全覆盖取消。

## （已完成存档）2026-12-05 · 待办：logit 冲突探针全量重跑（挂卡后执行）

背景：12-04/12-05 的函数空间冲突探针（`probe_logit_conflict.py`，192 位置 =
12 层 × 各 16，seed 0）出的结论（LH|top1一致|trained 深偏离、HH 中等、文风
token 对抗）成立，但暴露三个方法学问题，需要一次全量/加密重跑清掉：

1. **n=16 采样噪声**：中位数在双峰分布上错排。实例：LL|match=0|other 的
   n_conflict 中位 2.5 落在双峰间隙（16 位 = 5 个 11–31 + 11 个 0–3）；
   LH|match=0|other 的 conflict_mass 中位 0.016 vs 修剪均值 0.122（藏掉 3 个
   重位）；LH|match=1 内 trained 10/16 vs other 3/16 的重位差疑似噪声
   （Fisher p≈0.02）。
2. **口径不一致**：探针象限只用 (h_S,h_T)>1（无 KL 门槛），设计象限
   （`bal_joint4_*`，`make_balanced_quadrant_masks.py:144-147`）叠加
   **rkl1>0.2** 且做 (RKL,FKL) 4×4 分位配平。后果：LL 层 88% 位置
   rkl1≤0.2，"LL 零冲突"混入大量永不会进训练的近零 KL 位，不能代表设计
   口径的 LL；HH/HL/LH 受影响小（门槛通过率 95–98%）。
3. **mass 对反号力幅度盲**：mass=Σp_S(反号集)，反号集由合力 top-64 筛出，
   但计权不看力。1e-9 反号与大力反号同票；"打得多狠"目前只有
   `tokens.csv` 的 total_minforce（跨位置累计），无逐位置量化。

### 池子清单（来自 positions_mixed.npz 全池 86,803 + top1match_base）

| 象限 | 全池 | rkl1>0.2 | trained |
|---|---|---|---|
| HH | 4,672 | 4,480 | 0 |
| HL | 2,307 | 2,250 | 380 |
| LH | 3,031 | 2,889 | 380 |
| LL | 76,793 | 9,402 | 0 |

LH|top1一致 全量 1,369（trained 100 / other 1,269）；LH|top1不一致 1,662
（trained 280 / other 1,382）。

### 要改脚本（`scripts/analysis/probe_logit_conflict.py`）

- [x] 位置规格参数化：`--spec {legacy16,p0_lh,p1_ll,p1_hh,p2_hh_all,p2_ll_all,p2_hl}`，
  preset 均含 rkl1>0.2 门槛（trained/other 同口径）；`legacy16` 逐位复现
  12-04 的 192 位置（交集 192/192 已验证）；`--n-per-stratum` 可覆盖抽样数
- [x] 逐位置逐 token dump：`per_token.csv` 存反号集每个 token 的
  p_S/p_T/gz_R/gz_F/minforce（另存 force_top、c 基线到逐位置表）
- [x] 按力加权的冲突质量：`conflict_mass_w = Σ p_S·minforce/force_top` 和
  门槛版 `conflict_mass_t01`（minforce>1%·force_top）与原 mass 并列
- [x] 统计输出并列：t10（n≥10，去头尾各 ceil(10%)）、median、mean、
  重位占比（mass>0.5 / >0.1）；summary.csv 按 mass t10 降序
- [x] 分层 token 清单：`tokens_by_stratum.csv`（每层 top20 by minforce）
- [x] 前向提速：按长度排序、左 padding + 显式 position_ids 的批处理
  （bs 默认 8，OOM 自动减半），teacher/student 各一遍；**GPU 路径未实测
  （12-05 无卡），首跑建议先 `--spec legacy16` 全流程冒烟对比旧 summary**

### 运行优先级（时间预算内从上往下）

1. **P0：LH 全量 3,031**（trained/other 同口径对照 + LH|top1一致 深偏离
   验证，这是所有结论的锚点层）
2. **P1：LL 抽 rkl1>0.2 的 500 位**（验证"LL 近零"在正确口径下是否保持）
3. **P1：HH 抽 500 位**（弥散冲突的 token 构成 + 加密）
4. P2（时间允许）：HH/LL 全量、HL rkl1>0.2 全量

### 跑完后要回答的问题

- LH|match=1|trained 深偏离（t10 mass 0.519 / cos_fn 0.349）在全量下是否
  保持；双峰结构（重位 ~40%）是否稳定
- trained vs other 的真实差：12-05 初判是"4×4 配平的构成差 + 采样噪声"，
  rkl1 中位 0.559 vs 0.493 近同质；同口径全量后应能定论（注意 trained 在
  LH|top1一致 里只有 100 个，是天然小样本，结论要带 n）
- LL 在 rkl1>0.2 口径下是否仍近零（现读数 0.036 是被近零 KL 位稀释的）
- HH 弥散冲突（t10 mass 0.27）的 token 构成是否也是文风类
- 按力加权后严重度排序是否与 mass 排序一致（检验"小赌注+大力/大赌注+
  小力"两类是否存在）

### 跑完后加做：逐 token 冲突分析（2026-12-05 用户追加）

数据不需 GPU：新探针 `per_token.csv` 已存每个冲突 token 的
pS/pT/gzR/gzF/minforce，join `positions.csv` 的 force_top/c_baseline 后做：

- 类别构成（文风 vs 内容，沿用 opd_ckpt_kl_continuation.py 六分类），
  验证 HH 弥散冲突是否也是文风 token
- 反号带条件逐 token 验证（lr+1<c、pS>pT 占比）+ 力不对称
  （|gzR|/|gzF|：RKL 主导 / FKL 主导 / 均衡）
- mass 排序 vs 按力加权排序一致性（"大赌注小力 / 小赌注大力"四象限占比）
- 跨 stratum top-50 冲突 token 集 Jaccard（文风之争是否全层共享）
- 脚本：`scripts/analysis/analyze_logit_conflict_per_token.py`
  （区域去重 p2_*_all > p0_lh > p1_*，避免重叠样本重复计数）；
  产物 `outputs/logit_conflict_full_20261205/per_token_analysis/`

### 资源与产物

- 需挂卡（当前 12-05 开机无 GPU）；本机 5090 32GB，bf16 学生 1.7B + 老师 4B
- 产物：`outputs/logit_conflict_full_202612XX/`（REPORT_zh.md、
  summary_trim10.csv、per_token.csv、逐位置 csv）；跑完把本轮 192 位版本
  的结论标注"已被全量版取代/确认"
- 关联：`outputs/traj_run_sumrf_20261204/logit_conflict/`（REPORT 内已有
  12-05 修剪统计修正段与反号条件修正段，全量版要沿用这两个修正口径）

## 2026-12-04 · 结论补足：跨位置 loss 迁移的分层结构（确定性结论）

三个分析合并（pool/heldout/teacher 方向一致）：joint4 8 单臂的 top1 一致性分层
`outputs/bal_joint4_20261129/ll_top1_strata/REPORT_zh.md`
（`scripts/analysis/analyze_joint4_ll_top1.py`）、混合 `benefit` 臂对 LL 不一致
位置的影响 `outputs/mixed_loss_3arm_20261202/ll_top1_benefit/REPORT_zh.md`
（`scripts/analysis/analyze_mixed_benefit_ll_top1.py`）、混合 LL 分层
`outputs/mixed_loss_3arm_20261202/ll_strata/REPORT_zh.md`。

**原命题**：在 A 位置训练 RKL/FKL，会对其他位置产生"类似 RKL/FKL"的作用；
源位置不同，作用不同。补足后按层表述：

1. **迁移是"跷跷板"**：训练 loss L 使未训练位置的同种 KL 下降、异种 KL 变化
   （FKL 臂推高别处 RKL：LL 一致质量 ΔRKL −0.008~−0.075；RKL 臂推高别处 FKL
   集中见于 teacher 的 `hl_rkl`）。LL 臂对自己象限不特化（base KL≈0.2，
   地板效应），迁移是全局的。
2. **top1 一致性决定落点（核心分层）**：以 LL 为靶区，
   - top1 一致质量（≈94%）：所有臂只是 ±0.01~0.09 的地板扰动；唯一稳定的
     臂间差异是 **RKL 通道**——每个源区域的 RKL 臂都比自己的 FKL 臂好
     +0.02~0.03（ΔRKL差 +0.032~0.037，四源几乎相同），弥散在每个位置；
   - top1 不一致位置（≈5.6%）：效应大一个数量级，方向由 **FKL 通道**主导——
     除 hl_rkl 外所有臂都大幅改善，FKL 臂赢 RKL 臂 −0.22~−0.64，集中在
     base KL Q5。
   同一配对差在两个子群**符号相反** ⇒ 在数据集总体均值里近似抵消：
   这是 joint4 配对差"只在本象限显著"和混合 10 臂两两全 ns 的微观机制；
   "按象限/子群选方向"的收益只有分层后才可见。
3. **源区域调制幅度，不调制结构**：同区域（LL 臂）与跨区域臂（HH/HL/LH）
   在 LL 上的响应结构相同。幅度按通道分解：
   - FKL 收益通道（FKL 臂在不一致位置的 ΔFKL）：**LL/LH > HH > HL**
     （teacher +0.30/+0.36/+0.24/+0.01）；
   - RKL 通道（一致质量配对差）：跨源几乎相同（HL 略弱，pool/heldout 上
     Δtotal 差 −0.011/−0.015）；
   - **勿把配对差排序（HL 源差距最大 −0.64~−0.75）当成"HL 迁移最强"**：
     那是 hl_rkl 的 FKL 成分拖出来的，成分分解后 HL 的 FKL 收益反而最弱。
4. **例外与再现**：`hl_rkl` 让 LL 不一致位置**绝对变负仅见于 teacher**
   （Δtotal −0.335，ΔFKL −0.53；pool +1.12 / heldout +0.30 仍为正但最弱）；
   混合训练里"HL 点做 RKL"的拖累以半强度再现：`benefit − double_fkl`
   在不一致位置 −0.12/位置（ΔFKL −0.11，三数据集一致）——benefit 对这些
   位置仍 +0.48（正），但低于 double_fkl/lh_rand。
5. **通道强度 × 源/靶区域**（迁移矩阵
   `outputs/bal_joint4_20261129/transfer_matrix/REPORT_zh.md`，
   `scripts/analysis/analyze_joint4_transfer_matrix.py`；heldout/teacher 一致，
   改善%同序）：
   - **源排序（训练哪里产生的作用强，两通道一致）：LH > HH ≈ LL > HL**。
     LH-FKL 自象限是全矩阵最强单格（heldout 不一致位置 ΔFKL +3.08，
     改善 71%）；HL 源出象限迁移最弱（改善% 27–44% 为全场最低档），且其
     RKL 臂带特有交叉损害——teacher 不一致位置上四个靶区 ΔFKL 全负
     （−0.13~−0.55），其他源没有这个模式（heldout 上所有源 RKL 臂的
     ΔFKL 仍为正，只是小于 FKL 臂）。
   - **靶排序（作用落在哪最强）：RKL 作用最大落 HL 靶区，FKL 作用最大落
     LH 靶区**（heldout RKL 列 +1.19~1.27 / FKL 列 +2.25~3.08）。这与靶区
     base KL 结构对应（不一致位置 base RKL 以 HL 最大 2.85–2.90，base FKL
     以 LH 最大 2.64–4.37），改善%排序相同，不只是量级效应。特殊点：
     LH 是唯一**一致位置也大量吸收 FKL 改善**的靶区（heldout +0.75~1.19，
     teacher +0.05~0.28）。
   - **同象限特化很小**：不一致位置上对角线格只比所在列最强高 0–15%；
     "训练自己象限最有效"主要出现在一致质量的 RKL 通道（HL/HH 靶区
     +20–30%）。
6. **RKL/FKL 优化方向冲突的迹象（12-04 追问，待梯度探针确认）**：
   - **同位置干涉**：同 760 位置、同超参（step-1 分量逐位相同），纯 FKL 的
     `double_fkl` 把 fkl_sel 收到 0.0357，每位置加 RKL 的 `sum_rkl_fkl` 只收到
     0.0472（残差 +32%）；评测口径同向（LH380 FKL 残差 0.046 vs 0.063）。
   - **跨位置抵消（同 FKL 覆盖的 sum vs double）**：不一致位置 dFKL 增益
     −0.11（pool +1.192/+1.298；heldout +2.00/+2.11；teacher +0.49/+0.60），
     一致质量破坏小 +0.005——RKL 组件的更新方向"拿一致质量换分歧位置"，
     两数据集一致。
   - 机制假设：RKL mode-seeking（撤老师不支持的 mass）vs FKL mass-covering
     （铺开覆盖老师质量），在老师高熵/多峰的位置拉法相反——与冲突迹象集中
     在不一致/高 KL 位置一致。
   - **待办**：直接测 ∇RKL·∇FKL 余弦的探针已写好
     `scripts/analysis/probe_rkl_fkl_grad_cos.py`（分层：象限×top1match×是否
     760 训练点；逐位置 cos + 分组合成梯度 cos）。12-04 本机无 GPU
     （/dev/nvidia* 不存在），挂卡后运行，预计 5–10 分钟。

## 2026-12-02 · mixed-loss 三臂：两象限共同更新、逐位置 RKL/FKL

目的：joint4 八臂是“一臂一个象限、一个 loss”。本实验让 HL 与 LH 两类位置
共同更新同一个学生，验证“按象限选方向”的收益在混合训练里还能保留多少。

- 位置：从 `bal_joint4_HL` / `bal_joint4_LH`（各 760）固定随机各抽 **380**，
  共 760 个位置，三臂完全共用（种子 20261202；`half` 分配种子 20261203）。
- 三臂（每臂 760 个 loss 位置，380 RKL / 380 FKL）：
  - `benefit`：HL→RKL、LH→FKL（按 joint4 八臂实测方向修正）
  - `reverse`：HL→FKL、LH→RKL
  - `half`：象限内随机各半（190+190）
- 训练：200 步、lr 3e-6、bs 64、seed 0；`--loss mixed --fkl-flag` 已加入
  `train_fixed_pool_position_mask_loss.py`。
- 评测/分析：pool / heldout / teacher 逐臂评测 + 合并；新脚本
  `analyze_mixed_loss_3arm.py`（benefit−reverse / benefit−half / half−reverse
  的 cluster bootstrap 配对差，以及与 joint4 单臂的保留率）。
- 清理：已删 joint4 的 `hh_rkl`/`hh_fkl`/`ll_rkl`/`ll_fkl` 四个权重
  （约 13.2 GB，用户确认；清单在 `outputs/logs/mixed_loss_3arm_20261202/`）。
- 任务目录：`tasks/mixed_loss_3arm_20261202/`；输出
  `outputs/mixed_loss_3arm_20261202/`；日志
  `outputs/logs/mixed_loss_3arm_20261202/`；完成标志 `QUEUE_DONE`。
- 状态：2026-12-02 11:48 启动三臂队列，17:28 完成；三臂在 heldout 总体打平，
  teacher 总体 reverse 略优；方向效应按象限局部成立（HL/LH 都是 FKL 一侧的
  臂更好）。
- 2026-12-02 18:12 加训第四臂 `double_fkl`（同一 760 点，HL+LH 全 FKL），
  提供 `double_fkl−benefit`（只改 HL）和 `double_fkl−reverse`（只改 LH）
  两个单变量比较；完成标志 `QUEUE_DONE_DOUBLE_FKL`。
- 新增分析：`quadrant_contrib.csv`（总体差异的 HH/HL/LH/LL 贡献分解）和
  `direction_retention.csv`（混合臂方向净差 ÷ 单臂净差）。
- 2026-12-02 20:20 LL 分层（统一 full-vocab，LL=`H_S≤1 & H_T≤1`；
  `double_fkl−reverse`）：teacher LL 的 −0.0098 主要来自 **top1 一致的 94%
  位置各退一点**（mean total −0.021，贡献 −0.0164，几乎全是 ΔRKL −0.020）；
  top1 不一致的 5.2% 位置反而 favor double（mean +0.150，贡献 +0.0065，
  主要是 ΔFKL +0.121）。heldout/pool 同模式。报告：
  `outputs/mixed_loss_3arm_20261202/ll_strata/REPORT_zh.md`。
- 2026-12-02 20:25 启动第二轮 LH 规则配对臂：HL 固定 FKL；380 个 LH 按
  `p_T(学生 top-1)` 中位数（0.142）分 190 高支持 / 190 低支持。
  `lh_rule`（高→RKL、低→FKL）与 `lh_rule_rev`（高→FKL、低→RKL），
  各 570 FKL / 190 RKL；完成标志 `QUEUE_DONE_LH_RULE`。权重写 overlay
  `/root/ckpts/mixed_loss_3arm_20261202/`，outputs 下为软链。
- 2026-12-03 00:10 第二轮结果：heldout total double 0.2849 > lh_rule_rev
  0.2814 > lh_rule 0.2798 > 其余；teacher total reverse 0.0163 > half 0.0127
  > lh_rule 0.0123 > lh_rule_rev 0.0118 > double 0.0081。`lh_rule−double_fkl`
  在 teacher 上 LL 贡献 +0.0042、HL +0.0020（满足“追回 LL/HL”），
  heldout 总体 −0.0051；`lh_rule−reverse` heldout +0.0081（满足“保住 heldout”），
  teacher 总体 −0.0040。规则方向 `lh_rule−lh_rule_rev` 只在 LH 局部显著
  （heldout LH +0.0297、teacher LH +0.0141），HL/LL/总体不显著；两个规则臂
  相对 double 的 teacher LL/HL 恢复几乎相同，说明跨象限收益来自“有 190 个
  LH RKL 位置”本身，而不是 p_T 划分。
- 2026-12-03 00:12 启动生成正确率评测（base / reverse / double_fkl /
  lh_rule / lh_rule_rev；AIME24/25 + AMC23，n=8，T=1.0，top_p=1.0，
  max 12288，thinking off）；产物 `outputs/downstream_eval_20261203/`，
  完成标志 `DOWNSTREAM_DONE`。

---

## 2026-11-29 · 下一次实验：joint4 paired（同位置 RKL vs FKL）

决定：下一轮跑 **`bal_joint4_*`**，不跑 joint3。目的是做严格“同一批位置换 loss”的配对比较，验证“HL→RKL、LH→FKL”的方向匹配结论；11-28 主实验的 RKL/FKL 臂用的是两套不同位置（重叠 17–60%），只能做组间比较。

### 设计

- 位置：`tasks/balanced_quadrants_20261128/positions.npz` 里的 `bal_joint4_{HH,HL,LH,LL}`，每象限 760 个；RKL/FKL 两臂共用同一个 flag。
- 默认范围：先做 **HL/LH × {RKL,FKL} = 4 臂**；空间和时间允许再补 HH/LL。
- 训练：与 11-28 相同——200 步、lr 3e-6、bs 64、seed 0，同一 `selected_64.json`、base、teacher。
- 匹配质量（`summary.json`）：joint4 RKL SMD 0.141 / FKL 0.244 / total 0.177；joint3 为 0.173 / 0.334 / 0.195。joint4 更干净，所以选 joint4。
- joint4 只是二维分桶平衡，格内数值仍有差异；分析时要把 base RKL/FKL（或总 KL）作为协变量或分层变量。

### 执行要点

- 复制 `tasks/balanced_quadrants_20261128/run_train_eval.sh` 到新任务目录（或新 ROOT），把 `ARMS` 改为：

  ```
  "hl_rkl bal_joint4_HL rkl"
  "hl_fkl bal_joint4_HL fkl"
  "lh_rkl bal_joint4_LH rkl"
  "lh_fkl bal_joint4_LH fkl"
  ```

- **config.json 必须同步改 flag**：`analyze_heldout_stratified.py` 用 config 里的 `flag` 取训练位置做 kNN / KL 分位参考；沿用旧 config 会拿 `bal_rkl_match_*` / `bal_fkl_match_*` 当训练集，结果错误。
- 建议输出：`outputs/bal_joint4_20261129/`；日志 `outputs/logs/bal_joint4_20261129/`。
- 评测复用同一套 heldout repl64 / teacher 轨迹，数字可与 11-28 的 8 臂直接比较。
- 分析重点：同位置上的 RKL vs FKL 配对差（per-position Δ），按 base KL 分位 / 象限分层，再叠加 ANCOVA（协变量 base RKL、FKL 或 total）。
- 磁盘：每臂约 3.3 GB，4 臂 ≈13.2 GB；当前数据盘剩 4.8 GB、overlay 7.7 GB，**开跑前必须先清理**（可删 11-28 的 8 个 `step_0200` 权重，约 26.4 GB；保留 config/metrics）。

### 状态

- [x] 清理磁盘：先删更早任务数据（`long_run_20261112` 中间 step npz（保留 `step_0001`/`step_0500`）、`scripts/colab/unified_six_20261126/runs`、两个旧 zip），释放约 7 GB。
- [x] **2026-11-29 用户确认 11-28 权重有备份，已删除** 11-28 的 8 个 `model.safetensors`（数据盘 6 + overlay 2，约 27.5 GB）；各 run 的 `config.json` / `mask.json` / `metrics.jsonl` 和 eval 产物保留。清理后数据盘可用约 31 GB、overlay 约 14 GB。
- [x] 建 joint4 任务目录 + config（`tasks/joint4_paired_20261129/`；`config.json` 为 HL/LH 四臂，`config_all8.json` 为最终 8 臂）。
- [x] 训练 8 臂（阶段 1 13:16–20:42；阶段 2 20:43–04:03 完成）：
  - 阶段 1：`hl_rkl`/`hl_fkl`/`lh_rkl` 数据盘，`lh_fkl` overlay；
  - 阶段 2：`hh_rkl`/`hh_fkl`/`ll_rkl`/`ll_fkl` 全部数据盘，8 个权重全部保留。
- [x] pool / heldout / teacher 评测 + 配对分析（`analyze_joint4_paired.py`；8 臂 merge，所有分析 rc=0）。最终摘要：`outputs/bal_joint4_20261129/FINAL_SUMMARY_zh.md`。
- [x] 自动关机：`scripts/analysis/auto_shutdown_after_joint4_20261129.sh`（PID 33289）等待 `QUEUE_DONE_ALL8`，校验 8 个权重、全部 per-arm/merged eval、分层/teacher/paired 产物且无失败标记后才 `/usr/bin/shutdown -h now`；否则不关机。

---

## 2026-11-28 · 平衡版 4 象限 × {RKL, FKL} 实验（换 GPU 机器执行）

原 4 象限 × 2 loss 实验的象限位置数和 KL 大小差异很大。新设计固定每象限 **1,400** 个位置，并分 loss 匹配 KL（RKL 臂匹配 RKL，FKL 臂匹配 FKL，SMD≈0.04）；可选 paired 联合 4×4（N=760）仅作稳健性检查。

- 任务目录：`tasks/balanced_quadrants_20261128/`
  - `positions.npz`：8 个 arm 的 flag（`bal_rkl_match_*` / `bal_fkl_match_*`）
  - `config.json`：arm → model / flag / loss / quadrant
  - `run_train_eval.sh`：训练 8 arm + pool/heldout/teacher eval + 分层分析
  - `README_zh.md`：换机器清单、路径、命令、判读
- 新增分析：`scripts/analysis/analyze_heldout_stratified.py`
  - heldout 不只看整体；按同象限 / 熵距离 / loss-KL 百分位 / kNN 相似度 / top1 一致分组
  - 输出来看“分布相似的位置是否更容易受影响”
- 状态：**2026-11-28 12:14 已在本机（RTX 5090）启动队列**；先删除 11-27 的 9 个旧 `step_0200` 权重（清单见 `outputs/logs/bal_quad_20261128/deleted_weights_manifest_20261128.txt`，各 run 的 config/mask/metrics 保留）。
  - 存储：`hh/hl/lh` 六个 arm 写数据盘；`ll_rkl` / `ll_fkl` 写 `/root/ckpts/bal_quad_20261128/`（overlay），`outputs/bal_quad_20261128/{ll_rkl,ll_fkl}/train` 为软链。
  - eval 改为**逐 arm**（base+8 arms+teacher ≈39 GB，32 GB 卡会 OOM）：每个 arm 都跑完整 pool / heldout / teacher 整体 + 逐位置，再由 `merge_per_arm_evals.py` 合并；教师局部报告在 `teacher_quadrant/<arm>/`。详见 `RUN_STATUS_zh.md`。
  - 监控：`tail -f outputs/logs/bal_quad_20261128/queue.log`；完成标志 `outputs/bal_quad_20261128/QUEUE_DONE`。
  - 自动关机：`scripts/analysis/auto_shutdown_after_bal_quad_20261128.sh` 已后台启动；仅在 `QUEUE_DONE` + 全部评测/分析产物齐全 + 无失败标记时关机（日志 `outputs/logs/bal_quad_20261128/auto_shutdown.log`）。
  - **完成（2026-11-29 03:02）**：8 臂全部训练 + 评测完成，`QUEUE_DONE` 已生成。结果见 `outputs/bal_quad_20261128/heldout_stratified/SUMMARY_zh.md` 和 `outputs/bal_quad_20261128/eval/teacher_eval_summary.md`。关键结果：HL-RKL teacher RKL +14.4%（但 FKL −36.4%）；LH-FKL heldout FKL +51.1%、teacher FKL +10.7%（RKL −11.0%）；错配的 HL-FKL / LH-RKL 基本不迁移（−2.9% / −3.7%）。

---

## 2026-10-31 · 用 step40/step45 在 base 轨迹上的 KL 延续性，反推“真正对能力起作用”的蒸馏 token

### 背景

OPD `sample_reverse_kl` 训练的 plateau 区间保存了 3 个 checkpoint：

- step35：16k 验证 33.75%，32k 评测 35.00%
- step40：16k 验证 33.75%，32k 评测 33.33%
- step45：16k 验证 32.92%，32k 评测 32.50%

三者分数基本持平，但 step40/45 在训练目标上应该继续优化。一个自然的假设是：

> 如果某个位置/ token 的 KL 在 step35 → step40 → step45 之间**继续下降**，而总分不变，
> 那么这批 token 的蒸馏可能是在“真正学能力”（只是还没体现在 aggregate accuracy 上）；
> 反之，如果继续下降的仍是文风/格式 token，则更可能是与能力无关的漂移。

### 输入

- 题目与轨迹（已有，不需要重新生成）：
  - `outputs/opd_kl_diag_dapo/questions.pkl`（40 道 DAPO 留出题）
  - `outputs/opd_kl_diag_dapo/traj_base.pkl`（base 的 160 条轨迹 = 40 题 × n=4）
- 已有交叉打分：
  - `outputs/opd_kl_diag_dapo/logp_base.pkl`
  - `outputs/opd_kl_diag_dapo/logp_s35.pkl`
  - `outputs/opd_kl_diag_dapo/logp_teacher.pkl`
- 需要新增打分：
  - step40：`outputs/student-val4-OPD-sample_reverse_kl-teacher-teacher-lr1e-6-bs64-steps80/plateau/global_step_40/actor/huggingface`
  - step45：`.../plateau/global_step_45/actor/huggingface`

### 核心做法

只在 **base 的 160 条轨迹**上做前向（同一段文本，保证可比），计算每个位置的：

1. **top-20 union KL（tail-floored）**：`KL_s(y_t) = KL(p_s(·|context) ‖ p_teacher(·|context))`
   - 复用 `scripts/analysis/opd_kl_diagnose.py::topk_pair_metrics`
   - K=20，vocab=151936，尾部均匀补底
2. **实际 token gap**：`gap_s = log p_s(y_t) − log p_teacher(y_t)`

对每个位置得到 `KL_base, KL_s35, KL_s40, KL_s45`（以及 gap 版本），然后：

- `Δ35→40 = KL_s35 − KL_s40`
- `Δ40→45 = KL_s40 − KL_s45`
- **持续下降**：`Δ35→40 > 0 且 Δ40→45 > 0`（建议再加幅度阈值，例如每个 Δ > 0.02 或 0.05）
- 反过来定义 **停滞/回升**：`Δ35→40 ≤ 0 或 Δ40→45 ≤ 0`

### 实施步骤

1. **扩展模型路径**（`scripts/analysis/opd_kl_diagnose.py:43` 的 `MODEL_PATHS`）：

   ```python
   "s40": str(REPO_ROOT / "outputs/student-val4-OPD-sample_reverse_kl-teacher-teacher-lr1e-6-bs64-steps80/plateau/global_step_40/actor/huggingface"),
   "s45": str(REPO_ROOT / "outputs/student-val4-OPD-sample_reverse_kl-teacher-teacher-lr1e-6-bs64-steps80/plateau/global_step_45/actor/huggingface"),
   ```

2. **只对 base 轨迹打分**（避免把 480 条轨迹全部重算）：

   建一个只含 base 轨迹的目录，复用已有 `questions.pkl` / `traj_base.pkl`：

   ```bash
   mkdir -p outputs/opd_kl_diag_dapo_baseonly
   ln -sf ../opd_kl_diag_dapo/questions.pkl outputs/opd_kl_diag_dapo_baseonly/questions.pkl
   ln -sf ../opd_kl_diag_dapo/traj_base.pkl   outputs/opd_kl_diag_dapo_baseonly/traj_base.pkl
   ```

   然后分别打分（每次只加载一个模型，约 3 分钟/模型，产物约 200 MB/模型）：

   ```bash
   PYTHONPATH=src /root/miniconda3/envs/verl_opd/bin/python \
     scripts/analysis/opd_kl_diagnose.py score --dataset dapo \
     --model s40 --out outputs/opd_kl_diag_dapo_baseonly

   PYTHONPATH=src /root/miniconda3/envs/verl_opd/bin/python \
     scripts/analysis/opd_kl_diagnose.py score --dataset dapo \
     --model s45 --out outputs/opd_kl_diag_dapo_baseonly
   ```

   注意：`cmd_score` 会遍历 `MODEL_PATHS` 中所有存在 `traj_{gen}.pkl` 的模型；base-only 目录里只有 `traj_base.pkl`，所以只会给 base 轨迹打分。

3. **分析脚本** `scripts/analysis/opd_ckpt_kl_continuation.py`：

   - 从 `outputs/opd_kl_diag_dapo` 读 `logp_base/s35/teacher`，从 `..._baseonly` 读 `logp_s40/s45`
   - 对 base 的每个位置算 4 个 scorer 的 top-20 KL 和 exact gap
   - **位置级统计**：
     - 各 ckpt 的 KL 分布、均值、分位数
     - `KL_s35 → KL_s40 → KL_s45` 的单调/非单调比例
     - 按 `Δ35→40`、`Δ40→45` 分桶（如 4 个象限）
     - 持续下降位置中，base KL 是否也高（即“从高 KL 开始继续下降”）
   - **token 级统计**（n ≥ 200）：
     - 每个 token 的 `KL_s35 / KL_s40 / KL_s45` 和两个 Δ
     - 列出“持续下降”最明显的 token（按平均 Δ 和总 Δ）
     - 列出“停滞/回升”的 token
     - 按类别（english / punct / digit / latex / whitespace / chinese）汇总
     - 与已有结论对比：
       - base→s35 降幅大的 token（`perhaps/I/if/But/So/but/we/Wait` 等）
       - base→s35 仍高的 token（`Because/Alternatively/how/Similarly/First` 等）
   - **正确性切分**：
     - 用 `src/rewards/math_reward.compute_score` 给 160 条 base 轨迹打 reward
     - 比较 base-correct / base-incorrect 轨迹上的持续下降幅度
     - 按 40 道题聚合，看“某题持续下降更多”是否对应“该题在 step40/45 上更容易做对”（若后续补生成）
   - **例子**：
     - 持续下降最大的若干位置（token + 上下文 + 4 个 KL）
     - 停滞/回升最大的若干位置

4. **产物**：

   - `outputs/opd_kl_diag_dapo_baseonly/logp_s40.pkl`
   - `outputs/opd_kl_diag_dapo_baseonly/logp_s45.pkl`
   - `outputs/opd_kl_diag_dapo/ckpt_continuation/REPORT_zh.md`
   - `outputs/opd_kl_diag_dapo/ckpt_continuation/summary.txt`
   - `outputs/opd_kl_diag_dapo/ckpt_continuation/analysis.json`
   - 可选 CSV：`tokens_s35_s40_s45.csv`（每 token 的 KL/Δ）

### 判据：什么算“真正对能力起作用”

由于 35/40/45 的 aggregate accuracy 基本持平，**KL 继续下降本身不能直接证明能力提升**。建议按以下顺序解读：

1. **强候选**：持续下降集中在 reasoning-relevant token（digit、latex/symbol、数学词/公式结构），
   且在 base-incorrect 轨迹或“step35 差一点做对”的题上更明显。
2. **弱候选 / 可能只是文风漂移**：持续下降集中在 `But/Wait/So/perhaps/I` 等连接词、格式 token，
   且与 base 正确性、题目难度无相关性。
3. **反例**：某些位置 KL 在 35→45 反而上升，说明后续训练在局部“倒退”。

如果条件允许，建议补一个**验证实验**（不属于本任务的最小范围）：

- 用 step35/40/45 各生成同一批题（至少 40 题 × n=4，最好 n=16），得到每题准确率；
- 看“持续下降 token 的 KL 改善”是否能预测 step35 → step40/45 的 per-question 正确率变化；
- 如果没有任何预测力，则这批 KL 下降更像风格/置信度变化，而不是能力信号。

### 注意事项

- 本机 cgroup 内存上限约 **2 GB**；`logp_*.pkl` 每个约 575 MB，**不要同时 unpickle 多个**。
  建议每个 scorer 单独进程提取成紧凑数组（只保留 actual / top_ids / top_lps），或用
  `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` 在两次加载之间清 page cache。
- `analyze` 命令默认只处理 `traj_{gen}.pkl` 存在的 gen；新增 s40/s45 到 `MODEL_PATHS`
  不会影响现有 analyze 流程。
- 打分使用 vLLM `prompt_logprobs=20`，与现有 `logp_*.pkl` 完全同口径；
  确保 `--dataset dapo`、同一 `questions.pkl`、同一 `traj_base.pkl`。
- 位置对齐：s40/s45 的 `actual/top_ids/top_lps` 长度必须与 base 轨迹的 response 长度一致，
  不一致的位置要 mask 掉。
- top-20 KL 是近似（尾部均匀补底）；KL 的绝对值不要过度解读，重点看**同一位置跨 ckpt 的相对变化**。
- 现有报告：
  - `outputs/opd_kl_diag_dapo/teacher_path/REPORT_zh.md`
  - `outputs/opd_kl_diag_dapo/token_priority/REPORT_zh.md`
  - `outputs/opd_kl_diag_dapo/cross_token_diff/REPORT_zh.md`

### 状态（2026-10-31 完成）

- [x] 扩展 `MODEL_PATHS`
- [x] 生成 base-only s40/s45 logp
- [x] 写分析脚本并跑出报告
- [ ] （可选）生成 step35/40/45 轨迹做 per-question 验证

### 结果摘要

- 脚本：`scripts/analysis/opd_ckpt_kl_continuation.py`
- 报告：`outputs/opd_kl_diag_dapo/ckpt_continuation/REPORT_zh.md`
- 数据：`summary.txt`、`analysis.json`、`tokens_s35_s40_s45.csv`
- s40/s45 打分：`outputs/opd_kl_diag_dapo_baseonly/logp_{s40,s45}.pkl`

固定 base 的 160 条轨迹（1,135,055 个位置）后：

- 平均 top-20 KL：base 0.1079 → s35 0.0663 → s40 0.0618 → s45 0.0591。
  step35 贡献了 base→s45 累计降幅的 85.1%；s40+s45 合计只再降 0.0073
  （仅占 s35 剩余 KL 的 11.0%），中位数位置降幅只有 +0.0007。
- **继续下降的 token**：几乎全是英语连接词/文风 token
  （The / hold / Let / Given / First / Because / Wait / Alternatively…）；
  digit 类别 dtot 最小（+0.0034），latex/symbol +0.0051，English +0.0096。
  位置示例中降幅最大的是回答开头的 `好/嗯/Okay/Alright`。
- **step35 已降、后续停滞的 token**：严格口径（d0>0.05 且 dtot<0.005）只有 9 个类型，
  全为 English（considering / try / write / after / better / take / use / exactly / back）；
  相对口径（dtot/d0<0.10）16 个类型。真正反弹（d0>0.05 且 dtot<0）仅 2 个（use、better）。
- 正确性切分几乎无差异（base-correct dtot +0.0071 vs incorrect +0.0073），
  题级 acc 与 dtot 相关 Pearson=-0.084；token 级 d0 与 dtot 相关 +0.896，
  说明 s40/s45 只是按比例延续 step35 的修正，**没有能力相关的新 token 类别**。
- 结论：按判据属于**弱候选 / 文风漂移**，没有证据表明 step40/45 的额外 KL 下降对应能力提升。

## 2026-10-31 · 能力提升 vs 表述迁移的指标探索（已完成）

- 脚本：`scripts/analysis/opd_capability_metric.py`
- 报告：`outputs/opd_kl_diag_dapo/capability_metric/REPORT_zh.md`
- base 的 AIME24/25 32k 同口径评测：`outputs/eval_base32k/`（n=4）

关键结果：

| ckpt | pass@1 | pass@4 | maj@4 | 覆盖 | 完答条件准确率 | 平均输出字符 |
|---|---|---|---|---|---|---|
| base | 26.67% | 45.0% | 31.67% | 83.8% | 29.03% | 45.2k |
| s35 | 35.00% | 43.3% | 40.00% | 95.4% | 35.00% | 32.3k |
| s40 | 33.33% | 53.3% | 35.00% | 93.3% | 34.44% | 34.2k |
| s45 | 32.50% | 55.0% | 31.67% | 92.9% | 34.58% | 33.5k |

- base→s35 的固定预算 pass@1 +8.33pp（CI [+1.67,+15.42]）、覆盖率 +11.67pp
  （CI [+7.08,+16.67]）显著；但长度标准化后 base 34.7% vs s35 31.5%
  （CI 跨 0），说明增益主要来自“更短、更常答完”，同等长度下没有可检测的推理提升。
- s35→s40/45：maj@4 回落到 35%/31.7%，pass@4 升到 53.3%/55.0%，token KL 继续下降——
  只是探索更广/表述漂移，不是能力提升。
- **推荐能力指标**：固定预算 pass@1、maj@k（平票视为无多数）、完答条件准确率 + 覆盖率、
  长度标准化准确率、teacher 可解子集上的增益。
- **不要用**：top-20 KL、正确性判别 AUROC、答案位置 gold-token 偏好、pass@k（会持续上升）。

## 2026-11-06 · 待办：固定前缀全词表单步诊断（验证 RKL 尾部膨胀 / 相对支持边界）

### 目标

用全词表（或 top-16k）在固定前缀上直接测量单步 RKL 场，回答三件事：

1. `D_t = KL(p_S||p_T)`、`r_j = log(p_S/p_T)`、`v_j = p_j(D_t − r_j)`、`v̄` 是否能预测实际 `Δp` 的符号；
2. M_out 的增益到底落在 teacher 的哪个 rank/prob 区间：**相对支持边界（129–1k）** 还是 **深度尾部（>10k，p_T≈0）**；
3. correct-token mass `t`（teacher top-1 / gold token）与 tail mass 的竞争，是否能对应 per-question `maj@4` 的恢复。

### 输入

- Rollouts：`outputs/opd_step_pools_20261104/rollouts/step_000.jsonl`（32 prompts，~127k token，T=1.0）。
- 模型：
  - base：`/root/autodl-tmp/models/models/Qwen3-1.7B`
  - step_010/020/040/080：`outputs/Qwen3-1.7B-noeval-OPD-sample_reverse_kl-teacher-Qwen3-4B-Instruct-2507-lr1e-6-bs64-steps80/global_step_{10,20,40,80}/actor/huggingface`
  - teacher：`/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507`
- 现有 top-128 交叉核对：`outputs/entropy_absorption_20261104/{step_000,step_010,step_020,step_040,step_080,teacher}.npz`（同一批 rollouts）。
- 逐题 `maj@4`：`outputs/eval_curve_32k_ext/step_{000,040}/*.jsonl` + `outputs/eval_curve_32k/Qwen3-1.7B-OPD-Qwen3-4B-2507/step_{060,080}/*.jsonl`（boxed answer 提取 + gold from `val_*.parquet`）。

### 位置选择

- `entropy_absorption_20261104/step_000.npz` 的 entropy top 5–10%；
- 随机 2k 位置做对照；
- step_000→step_040 的 top-Δp 位置（可从现有 top-128 的 `logp_y` 估计）；
- 按 32 个 prompt 分层，目标 **5k–10k 个位置**，避免单 prompt 过密。

### 实现

1. 新脚本 `scripts/analysis/opd_fullvocab_single_step.py`。
2. Stage 1：选位置，保存 `positions.npz`（`prompt_index`, `pos`, `y_id`, response offset）。
3. Stage 2：每个模型 forward 整条 prompt+response；在选定位置取 `logits[pos-1]`，做 `log_softmax`；保存 top-16k `(ids, logp)` + tail mass；或保存所有模型 top-16k 并集 token 的 logprob（更省磁盘、`D_t` 更准）。
4. 计算：
   - `D_t`（top-16k + uniform tail floor；与 `opd/sample_kl` 0.26–0.45 对照）；
   - `r_j, v_j, v̄`；按 `r_j − D_t` 分桶；实际 `Δp` 用同一批位置的 step_000/010/020/040/080 对比；
   - `M_out(K) = 1 − Σ_{topK} p`，K = 128 / 1k / 4k / 16k；按 teacher rank/prob 分桶；
   - 对 `Δp > 0` 的 token，统计 teacher rank/prob 分布和 `r − D` 符号；
   - correct-token mass `t`（teacher top-1 / gold token）vs tail mass；与 `maj@4` 相关。
5. 产物：
   - `outputs/opd_fullvocab_single_step/REPORT_zh.md`
   - `analysis.json`
   - `positions.npz`
   - `topk_{tag}.npz`（每模型）
   - `rd_buckets.csv`、`mass_flow.csv`、`mout_by_rank.csv`、`correct_vs_tail.csv`

### 判据

- `D_t` 均值与现有 `sample_kl` 一致（~0.3–0.45）。
- 实际 `Δp > 0` 的比例与 `P(r < D_t)` 的吻合度应明显优于 rank 分层；报告 AUC / accuracy。
- 若增益集中在 **teacher rank 129–1k**，且这些 token 多为 `r < D_t` → “抬的是相对支持边界，不是深度尾部”成立；若集中在 **>10k 且 p_T≈0** → 不成立。
- `M_out(K)` 的池间变化应与 top-128 版本方向一致，且 K 越大越接近 full-vocab 真值。

### 口径注意

- **不用条件准确率**（`acc|boxed` / `acc|non-truncated`）：完答/截断是训练改变的内生变量，条件在它上面有选择偏差。
- 能力指标用固定预算 `pass@1`、`maj@k`（平票无多数）、`coverage` 分开报告。
- 这里的 `Δp` 是 10 步聚合，不是单步梯度；结论按“与 `r − D` 预测的一致性”表述，不宣称因果。

### 资源

- 4080 SUPER 32GB；1.7B/4B bf16；forward over ~127k token × 6 models，预计 **1–2h**（含 I/O）。
- 磁盘：top-16k × 5k–10k 位置 × 6 模型约 **1–3GB**；先估空间再跑。

### 状态

- [ ] 选位置
- [ ] 写 extractor
- [ ] 跑 6 个模型
- [ ] 分析 + 报告
- [ ] 与 top-128 结果交叉核对
