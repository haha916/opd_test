# joint4 paired 实验最终摘要（2026-11-30 04:03 完成）

8 臂：`{HH,HL,LH,LL} × {RKL,FKL}`，每象限 760 个相同训练位置（RKL/FKL 共用 flag），
200 步 / lr 3e-6 / bs 64 / seed 0。全部权重保留；11-28 权重已按用户指示删除（有备份）。

## Heldout repl64 整体降幅

| arm | RKL 降幅 | FKL 降幅 |
|---|---:|---:|
| HH-RKL | +30.2% | — |
| HH-FKL | — | +43.8% |
| HL-RKL | +25.9% | — |
| HL-FKL | — | +33.0% |
| LH-RKL | +28.5% | — |
| LH-FKL | — | +47.7% |
| LL-RKL | +27.5% | — |
| LL-FKL | — | +43.9% |

## Teacher 轨迹整体降幅（相对 base）

| arm | RKL red. | FKL red. |
|---|---:|---:|
| hl_rkl | +12.5% | −24.7% |
| hl_fkl | +6.1% | +0.7% |
| lh_rkl | +1.6% | +0.9% |
| lh_fkl | −6.5% | +8.6% |
| hh_rkl | +8.0% | −3.8% |
| hh_fkl | −0.2% | +6.4% |
| ll_rkl | +6.1% | −10.7% |
| ll_fkl | −2.1% | +4.5% |

## 同位置配对差（target quadrant；cRKL>0 = RKL臂更降RKL，cFKL<0 = FKL臂更降FKL）

| pair | heldout cRKL | heldout cFKL | teacher cRKL | teacher cFKL |
|---|---:|---:|---:|---:|
| HH | −0.011 | −0.204 | +0.055 | −0.136 |
| HL | +0.015 (CI 跨 0) | −0.172 | +0.147 | −0.100 |
| LH | −0.022 | −0.256 | +0.003 | −0.249 |
| LL | +0.011 | −0.036 | +0.032 | −0.022 |

## 判读

- **HL→RKL**：teacher 同象限 RKL 臂 RKL 降得更多（+0.147）、FKL 臂 FKL 降得更多（−0.100），
  方向吻合；heldout 的 cRKL 略正但不显著。
- **LH→FKL**：teacher / heldout 的 cFKL 都强负（−0.249 / −0.256），FKL 优势明确；
  但 heldout 上 FKL 臂连 RKL 也降得更多（cRKL −0.022），交叉指标与 11-28 组间结论有出入。
- **HH / LL**：teacher 上同样呈“各臂专精自己的 loss”；heldout 上 FKL 臂普遍更强。
- 总体：严格同位置配对下，“各 loss 臂在自己的 metric 上更优”在 teacher 轨迹上稳定成立；
  HL→RKL / LH→FKL 的定性方向在 teacher 上复现，幅度弱于 11-28 的组间结果。

## 产物

- `paired_analysis/REPORT_zh.md`（完整配对 + 分层 + ANCOVA）
- `heldout_stratified/SUMMARY_zh.md`
- `eval/teacher_eval_summary.md`
- `eval/{pool_position_kl,holdout_position_kl,teacher_position_kl}.npz`（8 臂）
- 8 个 `*/train/step_0200/model.safetensors`
