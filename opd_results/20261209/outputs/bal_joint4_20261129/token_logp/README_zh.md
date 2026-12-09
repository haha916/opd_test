# Q3 token 级 log-prob 提取（HL 同一批 760 个训练位置）

## 目的

HL-RKL 和 HL-FKL 使用**完全相同**的 `bal_joint4_HL` 760 个位置。换 loss 后：

- heldout 整体 FKL 降幅从 5.3% 提到 33.0%；
- heldout 整体 RKL 降幅从 25.9% 到 27.6%；
- 但 heldout HL 位置上的 ΔRKL 仍然是 RKL 臂略占优（0.906 vs 0.891）。

这个提取脚本记录 base、teacher、HL-RKL、HL-FKL 在**同一批 760 个训练位置**上的 token 级 log-prob，用来回答“换 KL 方向究竟修正了哪些 token 的概率，额外收益落在哪里”。

## 输入

| 内容 | 路径 |
|---|---|
| 位置 / flag | `tasks/joint4_paired_20261129/positions.npz`，flag `bal_joint4_HL` |
| union ids / base / teacher logp | `outputs/long_run_20261112/rkl/step_0001.npz` |
| 训练轨迹与 teacher logp | `outputs/multiquery_fixed_20261109/teacher_logp.jsonl` |
| 训练轨迹选择 | `tasks/balanced_quadrants_20261128/selected_64.json` |
| HL-RKL checkpoint | `outputs/bal_joint4_20261129/hl_rkl/train/step_0200` |
| HL-FKL checkpoint | `outputs/bal_joint4_20261129/hl_fkl/train/step_0200` |

`step_0001.npz` 里的 `u_ids` 是每个位置的 student/teacher top-60 union；脚本会在同一组 union ids 上记录每个模型的全词表 log-softmax，并额外保存 full-vocab logZ 和 top-k，便于把 union 概率还原成 full-vocab 概率。

## 直接运行（GPU 机器）

```bash
PY=/root/miniconda3/envs/verl_opd/bin/python
$PY -I scripts/analysis/record_joint4_token_logp.py \
  --positions-npz tasks/joint4_paired_20261129/positions.npz \
  --flag bal_joint4_HL \
  --union-npz outputs/long_run_20261112/rkl/step_0001.npz \
  --selected tasks/balanced_quadrants_20261128/selected_64.json \
  --data outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
           teacher=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507 \
           rkl=outputs/bal_joint4_20261129/hl_rkl/train/step_0200 \
           fkl=outputs/bal_joint4_20261129/hl_fkl/train/step_0200 \
  --device cuda \
  --out outputs/bal_joint4_20261129/token_logp/token_logp_hl.npz
```

- GPU 默认先试 `flash_attention_2`，不可用时回退 `sdpa`。
- 4 个模型顺序加载、顺序释放；1.7B 和 4B 不会同时驻留。
- 如果只想先验证位置对齐（不加载模型）：

```bash
$PY -I scripts/analysis/record_joint4_token_logp.py \
  --positions-npz tasks/joint4_paired_20261129/positions.npz \
  --flag bal_joint4_HL --dry-run \
  --models base=/root/autodl-tmp/models/models/Qwen3-1.7B \
  --out /tmp/token_logp_dryrun.npz
```

dry-run 会检查 positions / union / selected 三者是否对齐，并打印每个 trajectory 被选中的位置数（HL 共 61 条轨迹、760 个位置）。

## 输出格式

`token_logp_hl.npz`：

| key | shape | 说明 |
|---|---|---|
| `row` | (760,) | positions npz 的行号 |
| `traj` | (760,) | 轨迹编号（0–63） |
| `pos` | (760,) | response 内位置 |
| `u_ids` | (760, 120) | 该位置的 top-60 union token ids |
| `u_logp_<model>` | (760, 120) float16 | 全词表 log-softmax 在 union ids 上的值 |
| `lz_<model>` | (760,) float32 | 全词表 logZ |
| `top_ids_<model>` | (760, topk) int32 | 全词表 top-k ids |
| `top_lp_<model>` | (760, topk) float16 | 全词表 top-k log-prob |
| `model_names` | (4,) | base, teacher, rkl, fkl |
| `flag` | () | `bal_joint4_HL` |

旁边会写一个 `token_logp_hl.summary.json`，记录模型路径、设备、每个模型耗时、topk、位置数。

## 建议的分析顺序

1. **一致性检查**：用 `u_logp_base` / `u_logp_teacher` 与 `step_0001.npz` 的 `u_s_logp` / `u_t_logp` 对照；用记录的 `lz` 和 `top_lp` 重算每个位置的 full-vocab RKL/FKL，与 `eval/pool_position_kl.npz` 的 `rkl_base` / `rkl_hl_rkl` / `fkl_hl_fkl` 对比，确认提取无损。
2. **token 级 mass flow**：
   - 对每个 token id，计算 `p_base`, `p_rkl`, `p_fkl`（union + full-vocab top-k 合并）；
   - 比较 `p_rkl − p_base` 与 `p_fkl − p_base`，以及 `(p_fkl − p_rkl)`；
   - 按 token 类别（英文连接词、数字、LaTeX、标点/EOS）、teacher rank/prob 区间、teacher 覆盖/未覆盖区间分组。
3. **解释 FKL 的额外收益**：
   - 是更多质量搬到 teacher 覆盖的 token，还是更多质量从 student 错置的 token 移走？
   - 是在 teacher top-1 附近，还是在相对支持边界/尾部？
   - RKL vs FKL 在“同一批位置、同一批 token”上的差异，是否对应 heldout HL 上 RKL 略占优、而整体 FKL 大幅占优的模式？
4. **对齐 heldout**：在训练位置得到机制后，可对 heldout HL 位置再做一次同样的提取（需要 heldout 的 union/logp 记录；比训练位置多一步 union 构建），检查机制是否一致。

## 当前机器的限制

当前容器：

- `torch.cuda.is_available() = False`，没有 `/dev/nvidia*`；
- `nproc = 1`；
- cgroup memory limit = **2 GB**（`/sys/fs/cgroup/memory.max`）。

Qwen3-1.7B bf16 权重约 3.4 GB，加载就会被 OOM kill，所以本机连 base 模型都无法跑；dry-run 可以跑，但正式提取必须在 GPU/大内存机器上执行。脚本本身不依赖训练环境以外的额外数据；换机器后直接跑上面的命令即可。
