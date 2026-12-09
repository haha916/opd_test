# logit/函数空间冲突探针报告（方法1）

> **[2026-12-05 全量版已取代本报告的分层排序结论]** 本报告基于 n=16/层的
> 192 位采样。全量重跑（`outputs/logit_conflict_full_20261205/REPORT_zh.md`）
> 裁决：LH|一致|trained"唯一深偏离层"应改写为"LH|一致整层深偏离"
> （trained 0.327 / other 0.249，trained 特异性不成立，置换检验 ns）；
> LL"近零"改为双峰（88–92% 零 + 8–12% 重位，rkl1>0.2 口径）；
> HH 中等冲突、文风 token 构成、反号带条件被全量确认。
> 本报告的修正段（修剪统计、反号条件）仍然有效并已并入全量版。

日期：2026-12-05。数据：同 192 位置（seed 0），对 last-position logits z 求两个
KL 的梯度（151,936 维"逐 token 力"），闭式解已对 autograd 数值验证。
参数空间 cos 从 `outputs/grad_cos_probe_20261204` 并排 join。

## 核心发现

1. **函数空间 cos 系统性低于参数空间 cos，排序一致**：
   - LH|match=1|trained：**cos_fn=0.224**（param 0.531）—— 唯一深偏离层
   - LL/HL|m1 等：cos_fn 0.97-0.99（param 0.68-0.99）
   - 参数空间余弦是函数空间冲突的"稀释版"，但排序保真，可继续用作快速指标

2. **冲突质量（学生押在"被反向拉扯 token"上的概率质量）给出决定性数字**：
   - LH|m1|trained：**73.5% 的学生质量在打架** —— 机制实锤
   - HH：0.23-0.31；HL|m1 / LH|m0 等：0.005-0.02；LL：0
   - 冲突质量与 cos_fn 排序完全一致（一个量纲是概率质量，更直观）

3. **冲突 token = 文体/结构 token，全部 p_S ≫ p_T**：
   top: ' '(空格)、' with'、'This'、'.\n\n'、'We'、' so'、' problem'、'So'、
   ' through'、'---\n\n'。例：'This' p_S 1.00 vs p_T 0.26；'We' 0.59 vs 0.06。
   **冲突不在数学内容 token 上，在行文脚手架上** —— 学生（no-think 风格）的
   句式起手/连接词/排版习惯 vs teacher 的结构偏好，是 RKL(mode-seeking，
   强化学生自己的风格)与 FKL(covering，贴 teacher 结构)真正对抗的地方。
   证明"cos 粗"的担忧是对的：参数空间把这场文风之争平均进了 1.7B 维里。

   **（12-05 修正）**"全部 p_S ≫ p_T"引用的是 tokens.csv 的跨位置**求和**
   total_pS/total_pT，摊回逐位置是"温和高于"不是"悬殊"（'This' ≈0.20 vs
   0.05/位置）。按闭式解，反号发生的精确条件是：FKL 方向由 p_S−p_T 决定，
   RKL 方向由 lr+1−c 决定（lr=log(p_S/p_T)，c=1−H_S−E_pS[log p_T] 为学生
   自身平均基线）；反号带 = **lr+1<c 的"学生温和优于老师" token，且只在
   学生软态（c 大）时存在**。RKL 的方向语义是"按学生自己的平均支持基线
   重新分配质量"（基线以上压、以下抬），对强学生 favored token 同样往下压，
   并非"强化学生风格"。LL|m1 零冲突的机制：学生自信且与老师一致 → c 小 →
   反号带消失。

## 对前面结论的印证与修正

- LH|m1|trained 的偏离（cos 0.53/0.224、质量 73.5%）机制确认：学生软 + 错位
  + 大量押在自己风格 token 上 → 两份待办清单在这些 token 上反号
- LL|m1 在函数空间 cos=0.994、零冲突 —— 之前参数空间的低 cos(0.68) 确系
  梯度范数噪声，函数空间还它清白
- HH 层的冲突（0.23-0.31 质量）比之前认知更高 —— 值得后续关注

## 文件

- `positions.csv` — 逐位置：cos_fn、cos_param（并排）、conflict_mass、n_conflict
- `summary.csv` — 分层中位/均值
- `summary_trim10.csv` — 修剪统计（12-05 补：t10=去头尾各 2 个〔n=16 的 10% 向上取整，实为每侧 12.5%〕后取中间 12 个均值，附 median/mean/重冲突位占比）
- `tokens.csv` — top50 冲突 token（n_positions / total_pS / total_pT / 力度）
- 方法：`scripts/analysis/probe_logit_conflict.py`（闭式解已对 autograd 验证）

## 修剪统计修正（2026-12-05 应用户要求）

原表只给中位数，在 n=16、双峰分布下会错排。修剪后（t10）的排序变化：

- **LH|match=1|trained 仍是唯一深偏离层**：mass t10 0.519（median 0.735）、
  cos_fn t10 0.349——主结论对修剪稳健。
- **LH|match=0|other 从 median 0.016 升到 t10 0.122**（mean 0.190）：中位数把
  散布的重冲突位藏掉了；LH 象限两个 match 组都有散布冲突，原表述
  "LH 里只有 match=1 打"是中位数伪影，收回。
- HH 两层 t10 打平（0.271/0.262）；HL|match=0|trained 稳居第二梯队（0.245）。
- LL|match=0|other：t10 mass 仅 0.036，仍是近零层；其中位数 n_conflict=2.5
  是**双峰间隙伪影**（16 位里 6 个 n≤1、5 个 n=11–31，中位落在 (1+3)/2）。
  高 n 位是大 KL 处的微小反号力（例：n=31 的位 mass 仅 0.076）——
  **n_conflict 是不计幅度的符号计数，不能跨层比严重度**，比严重度用
  conflict_mass（或 t10）+ 重冲突位占比（mass>0.5 的位置百分比）。
- 提醒：修剪冲突质量会削掉部分"少数重位"信号（重位占比 <12.5% 的层，
  t10 会低估）；故同时保留 median/mean/pct 三口径，勿单看任一列。
