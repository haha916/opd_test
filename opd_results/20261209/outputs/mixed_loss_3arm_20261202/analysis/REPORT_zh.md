# mixed-loss 实验（10 臂，2026-12-02）

同一批 **760 个位置**（HL 380 + LH 380，joint4 mask 的固定随机子集）；各臂只改变每个位置的 loss 分配：

| arm | assignment |
|---|---|
| benefit | HL->RKL, LH->FKL |
| reverse | HL->FKL, LH->RKL |
| half | within each quadrant, random half FKL |
| double_fkl | HL->FKL, LH->FKL (all 760 FKL) |
| lh_rule | HL->FKL; LH high pT(student top1)->RKL, low pT->FKL |
| lh_rule_rev | HL->FKL; LH high pT(student top1)->FKL, low pT->RKL |
| lh_rand_s1 | HL->FKL; LH random 190 RKL / 190 FKL (mask seed 20261204) |
| lh_rand_s2 | HL->FKL; LH random 190 RKL / 190 FKL (mask seed 20261205) |
| lh_rand_s3 | HL->FKL; LH random 190 RKL / 190 FKL (mask seed 20261206) |
| sum_rkl_fkl | every one of the 760 positions gets RKL + FKL (plain sum) |

`double_fkl` 提供两个只改一项的比较：
- `double_fkl − benefit`：HL 从 RKL 换成 FKL，LH 固定 FKL；
- `double_fkl − reverse`：LH 从 RKL 换成 FKL，HL 固定 FKL。

`lh_rule` / `lh_rule_rev` 是第二轮：HL 固定 FKL，380 个 LH 按 `p_T(学生 top-1)` 中位数分成 190 高支持 / 190 低支持，两组方向对调。`lh_rule − lh_rule_rev` 是只改 LH 内部方向、同时固定 HL 的配对比较。

方向依据：joint4 八臂同位置配对结果（teacher 同象限 cRKL(HL)=+0.147、cFKL(LH)=−0.249；heldout LH 上 FKL 臂两项都更好）。

Δ = KL(base) − KL(arm)，正值 = 更接近教师。total = RKL + FKL。配对差的 CI 是按轨迹（pool/heldout）或按 row（teacher）做 cluster bootstrap 的 95% 区间。

## 0. 训练损失尺度（需要与方向效应一起读）

各臂把 RKL/FKL 放在不同象限，而各象限的 base loss 尺度不同（HL 的 RKL≈2.56 / FKL≈2.10；LH 的 RKL≈2.03 / FKL≈3.36），所以总 loss 尺度并不相等（大致 benefit > double_fkl > half > reverse）。下面的配对差是“按该协议实际训练”的净效应，包含这一尺度差。

| arm | step1 loss | 最后一步 loss | 全程平均 loss | RKL/FKL 位置比 |
|---|---:|---:|---:|---:|
| benefit | 3.0694 | 0.0606 | 0.6534 | 50% FKL |
| reverse | 2.0626 | 0.0564 | 0.5041 | 50% FKL |
| half | 2.5773 | 0.0579 | 0.5832 | 50% FKL |
| double_fkl | 2.8261 | 0.0357 | 0.5401 | 0% FKL |
| lh_rule | 2.7378 | 0.0394 | 0.5350 | 75% FKL |
| lh_rule_rev | 2.1509 | 0.0495 | 0.5088 | 75% FKL |
| lh_rand_s1 | 2.4776 | 0.0443 | 0.5193 | 75% FKL |
| lh_rand_s2 | 2.4795 | 0.0460 | 0.5234 | 75% FKL |
| lh_rand_s3 | 2.4858 | 0.0446 | 0.5265 | 75% FKL |
| sum_rkl_fkl | 5.1320 | 0.0820 | 1.1344 | 0% FKL |

## 1. 训练位置上的拟合（pool in-sample，760 点）

| arm | RKL Δ | FKL Δ | total Δ |
|---|---:|---:|---:|
| benefit | +2.2447 | +2.7043 | +4.9490 |
| reverse | +2.2485 | +2.6972 | +4.9457 |
| half | +2.2480 | +2.6950 | +4.9430 |
| double_fkl | +2.2635 | +2.7905 | +5.0541 |
| lh_rule | +2.2629 | +2.7762 | +5.0391 |
| lh_rule_rev | +2.2536 | +2.7287 | +4.9823 |
| lh_rand_s1 | +2.2584 | +2.7505 | +5.0089 |
| lh_rand_s2 | +2.2567 | +2.7455 | +5.0021 |
| lh_rand_s3 | +2.2586 | +2.7524 | +5.0111 |
| sum_rkl_fkl | +2.2713 | +2.7791 | +5.0504 |

### 按象限（pool in-sample）

| arm | HL RKL Δ | HL FKL Δ | LH RKL Δ | LH FKL Δ |
|---|---:|---:|---:|---:|
| benefit | +2.4725 | +1.8622 | +2.0169 | +3.5464 |
| reverse | +2.5060 | +2.0223 | +1.9910 | +3.3720 |
| half | +2.4842 | +1.9026 | +2.0119 | +3.4874 |
| double_fkl | +2.5060 | +2.0266 | +2.0210 | +3.5545 |
| lh_rule | +2.5066 | +2.0256 | +2.0192 | +3.5268 |
| lh_rule_rev | +2.5059 | +2.0241 | +2.0014 | +3.4332 |
| lh_rand_s1 | +2.5065 | +2.0250 | +2.0103 | +3.4760 |
| lh_rand_s2 | +2.5060 | +2.0249 | +2.0073 | +3.4660 |
| lh_rand_s3 | +2.5063 | +2.0249 | +2.0110 | +3.4800 |
| sum_rkl_fkl | +2.5150 | +2.0202 | +2.0277 | +3.5381 |

## 2. heldout repl64

### 全部 heldout 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 122159 | -0.0051 [-0.0073, -0.0031] | 41.7% | 28.1% |
| benefit−reverse | fkl | 122159 | +0.0043 [+0.0020, +0.0068] | 55.7% | 57.8% |
| benefit−reverse | total | 122159 | -0.0008 [-0.0042, +0.0026] | 46.3% | 48.4% |
| benefit−half | rkl | 122159 | -0.0030 [-0.0046, -0.0012] | 39.1% | 29.7% |
| benefit−half | fkl | 122159 | +0.0016 [+0.0002, +0.0030] | 56.2% | 60.9% |
| benefit−half | total | 122159 | -0.0014 [-0.0036, +0.0010] | 43.7% | 35.9% |
| half−reverse | rkl | 122159 | -0.0021 [-0.0041, -0.0005] | 50.0% | 40.6% |
| half−reverse | fkl | 122159 | +0.0028 [+0.0012, +0.0045] | 52.0% | 56.2% |
| half−reverse | total | 122159 | +0.0006 [-0.0024, +0.0033] | 51.8% | 51.6% |
| double_fkl−benefit | rkl | 122159 | -0.0040 [-0.0059, -0.0025] | 29.7% | 20.3% |
| double_fkl−benefit | fkl | 122159 | +0.0179 [+0.0158, +0.0207] | 58.3% | 100.0% |
| double_fkl−benefit | total | 122159 | +0.0139 [+0.0113, +0.0167] | 37.9% | 96.9% |
| double_fkl−reverse | rkl | 122159 | -0.0091 [-0.0116, -0.0073] | 29.8% | 6.2% |
| double_fkl−reverse | fkl | 122159 | +0.0223 [+0.0189, +0.0263] | 58.6% | 96.9% |
| double_fkl−reverse | total | 122159 | +0.0132 [+0.0092, +0.0174] | 38.8% | 87.5% |
| double_fkl−half | rkl | 122159 | -0.0070 [-0.0083, -0.0057] | 29.2% | 12.5% |
| double_fkl−half | fkl | 122159 | +0.0195 [+0.0169, +0.0226] | 58.4% | 100.0% |
| double_fkl−half | total | 122159 | +0.0125 [+0.0097, +0.0158] | 37.9% | 87.5% |
| lh_rule−lh_rule_rev | rkl | 122159 | -0.0014 [-0.0032, -0.0002] | 56.0% | 45.3% |
| lh_rule−lh_rule_rev | fkl | 122159 | -0.0002 [-0.0019, +0.0018] | 46.2% | 40.6% |
| lh_rule−lh_rule_rev | total | 122159 | -0.0016 [-0.0042, +0.0010] | 54.6% | 40.6% |
| lh_rule−double_fkl | rkl | 122159 | +0.0042 [+0.0034, +0.0050] | 70.9% | 90.6% |
| lh_rule−double_fkl | fkl | 122159 | -0.0093 [-0.0108, -0.0079] | 43.1% | 1.6% |
| lh_rule−double_fkl | total | 122159 | -0.0051 [-0.0069, -0.0035] | 63.4% | 17.2% |
| lh_rule−reverse | rkl | 122159 | -0.0049 [-0.0070, -0.0034] | 35.9% | 14.1% |
| lh_rule−reverse | fkl | 122159 | +0.0130 [+0.0105, +0.0160] | 60.6% | 95.3% |
| lh_rule−reverse | total | 122159 | +0.0081 [+0.0049, +0.0116] | 44.0% | 81.2% |
| lh_rule_rev−double_fkl | rkl | 122159 | +0.0056 [+0.0042, +0.0077] | 67.1% | 87.5% |
| lh_rule_rev−double_fkl | fkl | 122159 | -0.0091 [-0.0114, -0.0073] | 44.4% | 3.1% |
| lh_rule_rev−double_fkl | total | 122159 | -0.0035 [-0.0060, -0.0010] | 60.6% | 31.2% |

### heldout HL 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 3268 | -0.0251 [-0.0389, -0.0113] | 46.8% | 28.1% |
| benefit−reverse | fkl | 3268 | -0.0248 [-0.0436, -0.0097] | 47.8% | 32.8% |
| benefit−reverse | total | 3268 | -0.0499 [-0.0794, -0.0232] | 47.4% | 28.1% |
| benefit−half | rkl | 3268 | -0.0146 [-0.0251, -0.0045] | 45.5% | 35.9% |
| benefit−half | fkl | 3268 | -0.0121 [-0.0221, -0.0035] | 47.0% | 34.4% |
| benefit−half | total | 3268 | -0.0266 [-0.0442, -0.0103] | 46.8% | 34.4% |
| half−reverse | rkl | 3268 | -0.0105 [-0.0250, +0.0018] | 47.9% | 42.2% |
| half−reverse | fkl | 3268 | -0.0127 [-0.0244, -0.0030] | 49.0% | 45.3% |
| half−reverse | total | 3268 | -0.0233 [-0.0472, -0.0031] | 48.6% | 43.8% |
| double_fkl−benefit | rkl | 3268 | -0.0231 [-0.0348, -0.0102] | 37.2% | 26.6% |
| double_fkl−benefit | fkl | 3268 | +0.0327 [+0.0195, +0.0510] | 50.6% | 79.7% |
| double_fkl−benefit | total | 3268 | +0.0096 [-0.0134, +0.0385] | 42.5% | 53.1% |
| double_fkl−reverse | rkl | 3268 | -0.0482 [-0.0592, -0.0373] | 37.3% | 17.2% |
| double_fkl−reverse | fkl | 3268 | +0.0079 [-0.0017, +0.0178] | 49.7% | 60.9% |
| double_fkl−reverse | total | 3268 | -0.0403 [-0.0592, -0.0213] | 43.2% | 37.5% |
| double_fkl−half | rkl | 3268 | -0.0376 [-0.0491, -0.0255] | 37.0% | 21.9% |
| double_fkl−half | fkl | 3268 | +0.0206 [+0.0117, +0.0315] | 48.7% | 73.4% |
| double_fkl−half | total | 3268 | -0.0170 [-0.0349, +0.0039] | 42.1% | 40.6% |
| lh_rule−lh_rule_rev | rkl | 3268 | -0.0063 [-0.0153, +0.0019] | 47.8% | 46.9% |
| lh_rule−lh_rule_rev | fkl | 3268 | -0.0053 [-0.0126, +0.0012] | 49.6% | 40.6% |
| lh_rule−lh_rule_rev | total | 3268 | -0.0116 [-0.0267, +0.0020] | 48.3% | 43.8% |
| lh_rule−double_fkl | rkl | 3268 | +0.0195 [+0.0130, +0.0258] | 60.6% | 75.0% |
| lh_rule−double_fkl | fkl | 3268 | -0.0070 [-0.0115, -0.0030] | 52.4% | 35.9% |
| lh_rule−double_fkl | total | 3268 | +0.0125 [+0.0027, +0.0216] | 56.9% | 60.9% |
| lh_rule−reverse | rkl | 3268 | -0.0286 [-0.0379, -0.0195] | 39.9% | 20.3% |
| lh_rule−reverse | fkl | 3268 | +0.0008 [-0.0083, +0.0103] | 49.1% | 54.7% |
| lh_rule−reverse | total | 3268 | -0.0278 [-0.0453, -0.0108] | 44.5% | 40.6% |
| lh_rule_rev−double_fkl | rkl | 3268 | +0.0259 [+0.0174, +0.0346] | 59.9% | 75.0% |
| lh_rule_rev−double_fkl | fkl | 3268 | -0.0017 [-0.0084, +0.0051] | 51.6% | 40.6% |
| lh_rule_rev−double_fkl | total | 3268 | +0.0241 [+0.0106, +0.0387] | 56.2% | 65.6% |

### heldout LH 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 4581 | +0.0018 [-0.0074, +0.0104] | 53.3% | 54.7% |
| benefit−reverse | fkl | 4581 | +0.0717 [+0.0535, +0.0891] | 65.1% | 75.0% |
| benefit−reverse | total | 4581 | +0.0735 [+0.0479, +0.0969] | 60.8% | 70.3% |
| benefit−half | rkl | 4581 | -0.0030 [-0.0087, +0.0033] | 49.6% | 34.4% |
| benefit−half | fkl | 4581 | +0.0232 [+0.0131, +0.0335] | 57.7% | 62.5% |
| benefit−half | total | 4581 | +0.0202 [+0.0058, +0.0341] | 54.0% | 59.4% |
| half−reverse | rkl | 4581 | +0.0048 [-0.0016, +0.0108] | 53.7% | 65.6% |
| half−reverse | fkl | 4581 | +0.0485 [+0.0365, +0.0600] | 63.9% | 76.6% |
| half−reverse | total | 4581 | +0.0533 [+0.0362, +0.0698] | 60.4% | 75.0% |
| double_fkl−benefit | rkl | 4581 | +0.0126 [+0.0071, +0.0177] | 60.8% | 79.7% |
| double_fkl−benefit | fkl | 4581 | +0.1044 [+0.0955, +0.1152] | 76.6% | 100.0% |
| double_fkl−benefit | total | 4581 | +0.1170 [+0.1049, +0.1307] | 71.6% | 98.4% |
| double_fkl−reverse | rkl | 4581 | +0.0144 [+0.0056, +0.0226] | 61.3% | 68.8% |
| double_fkl−reverse | fkl | 4581 | +0.1761 [+0.1603, +0.1916] | 82.0% | 95.3% |
| double_fkl−reverse | total | 4581 | +0.1906 [+0.1675, +0.2127] | 75.5% | 95.3% |
| double_fkl−half | rkl | 4581 | +0.0096 [+0.0049, +0.0140] | 59.3% | 68.8% |
| double_fkl−half | fkl | 4581 | +0.1276 [+0.1183, +0.1372] | 79.3% | 98.4% |
| double_fkl−half | total | 4581 | +0.1372 [+0.1252, +0.1490] | 73.0% | 98.4% |
| lh_rule−lh_rule_rev | rkl | 4581 | -0.0004 [-0.0060, +0.0050] | 48.5% | 53.1% |
| lh_rule−lh_rule_rev | fkl | 4581 | +0.0300 [+0.0172, +0.0434] | 56.1% | 75.0% |
| lh_rule−lh_rule_rev | total | 4581 | +0.0297 [+0.0124, +0.0461] | 53.4% | 70.3% |
| lh_rule−double_fkl | rkl | 4581 | -0.0030 [-0.0065, +0.0006] | 43.0% | 37.5% |
| lh_rule−double_fkl | fkl | 4581 | -0.0566 [-0.0642, -0.0494] | 27.6% | 0.0% |
| lh_rule−double_fkl | total | 4581 | -0.0596 [-0.0697, -0.0495] | 32.8% | 3.1% |
| lh_rule−reverse | rkl | 4581 | +0.0115 [+0.0052, +0.0174] | 60.0% | 68.8% |
| lh_rule−reverse | fkl | 4581 | +0.1195 [+0.1072, +0.1322] | 77.6% | 95.3% |
| lh_rule−reverse | total | 4581 | +0.1310 [+0.1137, +0.1484] | 71.8% | 93.8% |
| lh_rule_rev−double_fkl | rkl | 4581 | -0.0026 [-0.0086, +0.0034] | 45.6% | 39.1% |
| lh_rule_rev−double_fkl | fkl | 4581 | -0.0866 [-0.0992, -0.0748] | 27.9% | 4.7% |
| lh_rule_rev−double_fkl | total | 4581 | -0.0892 [-0.1062, -0.0722] | 34.6% | 7.8% |

### heldout 各臂整体

| arm | RKL Δ | FKL Δ | total Δ | total 相对降幅 |
|---|---:|---:|---:|---:|
| benefit | +0.0974 | +0.1735 | +0.2709 | +34.2% |
| reverse | +0.1025 | +0.1692 | +0.2717 | +34.3% |
| half | +0.1004 | +0.1719 | +0.2723 | +34.4% |
| double_fkl | +0.0934 | +0.1915 | +0.2849 | +36.0% |
| lh_rule | +0.0976 | +0.1822 | +0.2798 | +35.3% |
| lh_rule_rev | +0.0990 | +0.1823 | +0.2814 | +35.5% |
| lh_rand_s1 | +0.0979 | +0.1820 | +0.2798 | +35.3% |
| lh_rand_s2 | +0.0979 | +0.1798 | +0.2777 | +35.1% |
| lh_rand_s3 | +0.0980 | +0.1798 | +0.2779 | +35.1% |
| sum_rkl_fkl | +0.0992 | +0.1739 | +0.2731 | +34.5% |

## 3. teacher 轨迹

### 全部 teacher 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 2204546 | -0.0109 [-0.0115, -0.0102] | 35.0% | 5.8% |
| benefit−reverse | fkl | 2204546 | +0.0013 [+0.0008, +0.0017] | 47.3% | 46.8% |
| benefit−reverse | total | 2204546 | -0.0096 [-0.0104, -0.0088] | 37.9% | 7.5% |
| benefit−half | rkl | 2204546 | -0.0067 [-0.0071, -0.0064] | 34.2% | 6.2% |
| benefit−half | fkl | 2204546 | +0.0008 [+0.0005, +0.0010] | 48.3% | 55.8% |
| benefit−half | total | 2204546 | -0.0060 [-0.0065, -0.0055] | 36.8% | 10.5% |
| half−reverse | rkl | 2204546 | -0.0041 [-0.0045, -0.0037] | 44.3% | 12.2% |
| half−reverse | fkl | 2204546 | +0.0005 [+0.0002, +0.0007] | 48.4% | 42.0% |
| half−reverse | total | 2204546 | -0.0036 [-0.0042, -0.0031] | 45.8% | 18.0% |
| double_fkl−benefit | rkl | 2204546 | -0.0118 [-0.0123, -0.0113] | 19.7% | 3.5% |
| double_fkl−benefit | fkl | 2204546 | +0.0132 [+0.0127, +0.0138] | 45.6% | 100.0% |
| double_fkl−benefit | total | 2204546 | +0.0014 [+0.0007, +0.0021] | 25.6% | 68.0% |
| double_fkl−reverse | rkl | 2204546 | -0.0227 [-0.0235, -0.0218] | 18.2% | 0.5% |
| double_fkl−reverse | fkl | 2204546 | +0.0145 [+0.0139, +0.0152] | 44.7% | 100.0% |
| double_fkl−reverse | total | 2204546 | -0.0082 [-0.0089, -0.0075] | 24.7% | 15.0% |
| double_fkl−half | rkl | 2204546 | -0.0186 [-0.0193, -0.0179] | 18.2% | 0.8% |
| double_fkl−half | fkl | 2204546 | +0.0140 [+0.0134, +0.0146] | 44.8% | 100.0% |
| double_fkl−half | total | 2204546 | -0.0046 [-0.0053, -0.0038] | 24.6% | 35.2% |
| lh_rule−lh_rule_rev | rkl | 2204546 | -0.0001 [-0.0005, +0.0003] | 57.9% | 44.0% |
| lh_rule−lh_rule_rev | fkl | 2204546 | +0.0006 [+0.0002, +0.0010] | 49.3% | 40.8% |
| lh_rule−lh_rule_rev | total | 2204546 | +0.0005 [-0.0002, +0.0012] | 57.6% | 38.8% |
| lh_rule−double_fkl | rkl | 2204546 | +0.0100 [+0.0096, +0.0103] | 80.2% | 97.0% |
| lh_rule−double_fkl | fkl | 2204546 | -0.0057 [-0.0060, -0.0054] | 55.4% | 0.0% |
| lh_rule−double_fkl | total | 2204546 | +0.0042 [+0.0038, +0.0047] | 75.2% | 71.5% |
| lh_rule−reverse | rkl | 2204546 | -0.0127 [-0.0133, -0.0122] | 24.0% | 1.5% |
| lh_rule−reverse | fkl | 2204546 | +0.0088 [+0.0083, +0.0092] | 48.3% | 96.2% |
| lh_rule−reverse | total | 2204546 | -0.0040 [-0.0045, -0.0034] | 29.8% | 20.0% |
| lh_rule_rev−double_fkl | rkl | 2204546 | +0.0101 [+0.0096, +0.0106] | 74.5% | 98.5% |
| lh_rule_rev−double_fkl | fkl | 2204546 | -0.0063 [-0.0067, -0.0060] | 53.5% | 5.0% |
| lh_rule_rev−double_fkl | total | 2204546 | +0.0037 [+0.0032, +0.0043] | 70.0% | 80.5% |

### teacher HL 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 152212 | -0.0313 [-0.0335, -0.0291] | 41.3% | 14.0% |
| benefit−reverse | fkl | 152212 | -0.0040 [-0.0058, -0.0024] | 46.3% | 30.0% |
| benefit−reverse | total | 152212 | -0.0354 [-0.0387, -0.0320] | 43.3% | 16.2% |
| benefit−half | rkl | 152212 | -0.0181 [-0.0196, -0.0166] | 43.0% | 17.8% |
| benefit−half | fkl | 152212 | -0.0022 [-0.0030, -0.0013] | 46.8% | 37.0% |
| benefit−half | total | 152212 | -0.0203 [-0.0222, -0.0183] | 44.6% | 17.8% |
| half−reverse | rkl | 152212 | -0.0132 [-0.0148, -0.0116] | 45.2% | 22.5% |
| half−reverse | fkl | 152212 | -0.0019 [-0.0030, -0.0007] | 47.9% | 33.2% |
| half−reverse | total | 152212 | -0.0151 [-0.0176, -0.0127] | 46.3% | 25.8% |
| double_fkl−benefit | rkl | 152212 | -0.0443 [-0.0461, -0.0426] | 33.0% | 6.2% |
| double_fkl−benefit | fkl | 152212 | +0.0146 [+0.0135, +0.0159] | 45.1% | 96.0% |
| double_fkl−benefit | total | 152212 | -0.0297 [-0.0321, -0.0270] | 38.2% | 25.8% |
| double_fkl−reverse | rkl | 152212 | -0.0757 [-0.0777, -0.0736] | 29.2% | 4.8% |
| double_fkl−reverse | fkl | 152212 | +0.0106 [+0.0091, +0.0121] | 43.0% | 76.5% |
| double_fkl−reverse | total | 152212 | -0.0651 [-0.0680, -0.0620] | 34.9% | 10.5% |
| double_fkl−half | rkl | 152212 | -0.0624 [-0.0644, -0.0604] | 30.5% | 5.2% |
| double_fkl−half | fkl | 152212 | +0.0125 [+0.0114, +0.0136] | 43.9% | 91.8% |
| double_fkl−half | total | 152212 | -0.0499 [-0.0526, -0.0473] | 36.0% | 15.5% |
| lh_rule−lh_rule_rev | rkl | 152212 | -0.0030 [-0.0050, -0.0010] | 48.5% | 39.8% |
| lh_rule−lh_rule_rev | fkl | 152212 | +0.0051 [+0.0033, +0.0068] | 50.9% | 50.7% |
| lh_rule−lh_rule_rev | total | 152212 | +0.0021 [-0.0014, +0.0056] | 49.6% | 43.2% |
| lh_rule−double_fkl | rkl | 152212 | +0.0315 [+0.0301, +0.0328] | 66.0% | 92.5% |
| lh_rule−double_fkl | fkl | 152212 | -0.0021 [-0.0028, -0.0014] | 57.4% | 29.8% |
| lh_rule−double_fkl | total | 152212 | +0.0294 [+0.0275, +0.0311] | 62.5% | 80.8% |
| lh_rule−reverse | rkl | 152212 | -0.0442 [-0.0458, -0.0426] | 34.7% | 7.0% |
| lh_rule−reverse | fkl | 152212 | +0.0085 [+0.0070, +0.0101] | 45.2% | 72.2% |
| lh_rule−reverse | total | 152212 | -0.0357 [-0.0384, -0.0329] | 39.1% | 14.0% |
| lh_rule_rev−double_fkl | rkl | 152212 | +0.0345 [+0.0327, +0.0363] | 63.5% | 91.0% |
| lh_rule_rev−double_fkl | fkl | 152212 | -0.0071 [-0.0086, -0.0057] | 54.4% | 32.2% |
| lh_rule_rev−double_fkl | total | 152212 | +0.0273 [+0.0242, +0.0302] | 59.7% | 80.0% |

### teacher LH 位置

| contrast | metric | n | 配对差 [95% CI] | 位置正比例 | 轨迹正比例 |
|---|---|---:|---|---:|---:|
| benefit−reverse | rkl | 41732 | -0.0047 [-0.0063, -0.0031] | 49.4% | 37.4% |
| benefit−reverse | fkl | 41732 | +0.0551 [+0.0517, +0.0583] | 65.5% | 88.9% |
| benefit−reverse | total | 41732 | +0.0504 [+0.0461, +0.0547] | 60.1% | 81.6% |
| benefit−half | rkl | 41732 | -0.0017 [-0.0029, -0.0005] | 49.9% | 41.2% |
| benefit−half | fkl | 41732 | +0.0290 [+0.0268, +0.0311] | 62.1% | 84.6% |
| benefit−half | total | 41732 | +0.0273 [+0.0244, +0.0302] | 57.9% | 75.5% |
| half−reverse | rkl | 41732 | -0.0030 [-0.0041, -0.0019] | 49.1% | 39.1% |
| half−reverse | fkl | 41732 | +0.0261 [+0.0239, +0.0282] | 59.3% | 83.8% |
| half−reverse | total | 41732 | +0.0231 [+0.0203, +0.0260] | 56.0% | 74.0% |
| double_fkl−benefit | rkl | 41732 | +0.0040 [+0.0029, +0.0052] | 54.8% | 67.4% |
| double_fkl−benefit | fkl | 41732 | +0.1028 [+0.0999, +0.1058] | 81.7% | 98.7% |
| double_fkl−benefit | total | 41732 | +0.1068 [+0.1034, +0.1103] | 73.7% | 98.0% |
| double_fkl−reverse | rkl | 41732 | -0.0007 [-0.0022, +0.0009] | 53.5% | 49.2% |
| double_fkl−reverse | fkl | 41732 | +0.1579 [+0.1541, +0.1620] | 86.0% | 99.5% |
| double_fkl−reverse | total | 41732 | +0.1572 [+0.1527, +0.1622] | 76.3% | 97.7% |
| double_fkl−half | rkl | 41732 | +0.0023 [+0.0011, +0.0035] | 54.0% | 58.1% |
| double_fkl−half | fkl | 41732 | +0.1318 [+0.1285, +0.1352] | 84.9% | 99.0% |
| double_fkl−half | total | 41732 | +0.1341 [+0.1302, +0.1380] | 75.7% | 98.0% |
| lh_rule−lh_rule_rev | rkl | 41732 | -0.0033 [-0.0046, -0.0021] | 48.1% | 38.1% |
| lh_rule−lh_rule_rev | fkl | 41732 | +0.0175 [+0.0154, +0.0197] | 55.4% | 76.5% |
| lh_rule−lh_rule_rev | total | 41732 | +0.0141 [+0.0112, +0.0171] | 52.8% | 67.4% |
| lh_rule−double_fkl | rkl | 41732 | -0.0005 [-0.0013, +0.0004] | 48.1% | 47.5% |
| lh_rule−double_fkl | fkl | 41732 | -0.0568 [-0.0588, -0.0548] | 24.0% | 1.5% |
| lh_rule−double_fkl | total | 41732 | -0.0573 [-0.0598, -0.0549] | 32.1% | 2.5% |
| lh_rule−reverse | rkl | 41732 | -0.0012 [-0.0024, +0.0000] | 52.6% | 46.5% |
| lh_rule−reverse | fkl | 41732 | +0.1011 [+0.0985, +0.1039] | 79.6% | 98.2% |
| lh_rule−reverse | total | 41732 | +0.0999 [+0.0967, +0.1035] | 71.5% | 96.2% |
| lh_rule_rev−double_fkl | rkl | 41732 | +0.0029 [+0.0016, +0.0041] | 49.8% | 61.6% |
| lh_rule_rev−double_fkl | fkl | 41732 | -0.0743 [-0.0766, -0.0721] | 24.9% | 2.5% |
| lh_rule_rev−double_fkl | total | 41732 | -0.0714 [-0.0745, -0.0687] | 32.8% | 6.1% |

### teacher 各臂整体

| arm | RKL Δ | FKL Δ | total Δ | total 相对降幅 |
|---|---:|---:|---:|---:|
| benefit | +0.0023 | +0.0044 | +0.0067 | +0.8% |
| reverse | +0.0131 | +0.0031 | +0.0163 | +2.1% |
| half | +0.0090 | +0.0036 | +0.0127 | +1.6% |
| double_fkl | -0.0096 | +0.0176 | +0.0081 | +1.0% |
| lh_rule | +0.0004 | +0.0119 | +0.0123 | +1.6% |
| lh_rule_rev | +0.0005 | +0.0113 | +0.0118 | +1.5% |
| lh_rand_s1 | +0.0017 | +0.0112 | +0.0129 | +1.6% |
| lh_rand_s2 | +0.0038 | +0.0112 | +0.0150 | +1.9% |
| lh_rand_s3 | +0.0022 | +0.0113 | +0.0134 | +1.7% |
| sum_rkl_fkl | +0.0065 | +0.0049 | +0.0114 | +1.4% |

## 4. 总体差异的象限贡献（total）

每格 = 该象限的逐位置平均差（括号内为对总体平均差的贡献 = 平均差 × 位置占比）。贡献相加等于总体平均差；这能解释为什么局部排序清楚、总体却接近打平。

### heldout

| contrast | HH | HL | LH | LL | 总体 |
|---|---:|---:|---:|---:|---:|
| benefit−reverse | +0.0115 (+0.0007) | -0.0499 (-0.0013) | +0.0735 (+0.0028) | -0.0033 (-0.0029) | -0.0008 |
| double_fkl−benefit | +0.0735 (+0.0047) | +0.0096 (+0.0003) | +0.1170 (+0.0044) | +0.0053 (+0.0046) | +0.0139 |
| double_fkl−reverse | +0.0851 (+0.0054) | -0.0403 (-0.0011) | +0.1906 (+0.0071) | +0.0020 (+0.0017) | +0.0132 |
| lh_rule−lh_rule_rev | +0.0194 (+0.0012) | -0.0116 (-0.0003) | +0.0297 (+0.0011) | -0.0042 (-0.0036) | -0.0016 |
| lh_rule−double_fkl | -0.0219 (-0.0014) | +0.0125 (+0.0003) | -0.0596 (-0.0022) | -0.0021 (-0.0018) | -0.0051 |
| lh_rule−reverse | +0.0632 (+0.0040) | -0.0278 (-0.0007) | +0.1310 (+0.0049) | -0.0001 (-0.0001) | +0.0081 |

### teacher

| contrast | HH | HL | LH | LL | 总体 |
|---|---:|---:|---:|---:|---:|
| benefit−reverse | +0.0029 (+0.0002) | -0.0354 (-0.0024) | +0.0504 (+0.0010) | -0.0100 (-0.0083) | -0.0096 |
| double_fkl−benefit | +0.0369 (+0.0028) | -0.0297 (-0.0020) | +0.1068 (+0.0020) | -0.0017 (-0.0014) | +0.0014 |
| double_fkl−reverse | +0.0397 (+0.0031) | -0.0651 (-0.0045) | +0.1572 (+0.0030) | -0.0117 (-0.0098) | -0.0082 |
| lh_rule−lh_rule_rev | +0.0079 (+0.0006) | +0.0021 (+0.0001) | +0.0141 (+0.0003) | -0.0006 (-0.0005) | +0.0005 |
| lh_rule−double_fkl | -0.0110 (-0.0008) | +0.0294 (+0.0020) | -0.0573 (-0.0011) | +0.0050 (+0.0042) | +0.0042 |
| lh_rule−reverse | +0.0288 (+0.0022) | -0.0357 (-0.0025) | +0.0999 (+0.0019) | -0.0067 (-0.0056) | -0.0040 |

### pool

| contrast | train_HL380 | train_LH380 | pool_other | 总体 |
|---|---:|---:|---:|---:|
| benefit−reverse | -0.1936 (-0.0008) | +0.2003 (+0.0009) | -0.0036 (-0.0036) | -0.0036 |
| double_fkl−benefit | +0.1979 (+0.0009) | +0.0123 (+0.0001) | +0.0128 (+0.0126) | +0.0136 |
| double_fkl−reverse | +0.0043 (+0.0000) | +0.2125 (+0.0009) | +0.0091 (+0.0091) | +0.0100 |
| lh_rule−lh_rule_rev | +0.0021 (+0.0000) | +0.1114 (+0.0005) | -0.0030 (-0.0029) | -0.0025 |
| lh_rule−double_fkl | -0.0004 (-0.0000) | -0.0295 (-0.0001) | -0.0043 (-0.0042) | -0.0043 |
| lh_rule−reverse | +0.0038 (+0.0000) | +0.1830 (+0.0008) | +0.0049 (+0.0048) | +0.0057 |

## 5. 方向净差的保留（混合臂净差 ÷ 单臂净差）

HL 看 FKL 的优势（`reverse−benefit` vs `hl_fkl−hl_rkl`）；LH 看 FKL 的优势（`benefit−reverse` vs `lh_fkl−lh_rkl`）。正比值 = 混合臂保留了同向净差；负值 = 方向翻转。该比值是混合臂之间的净差相对单臂净差缩小了多少，不能单独区分“本象限换 loss”与“另一象限迁移”的贡献。

| dataset | subset | mixed pair | 单臂净差 | 混合净差 | ratio | 方向翻转 |
|---|---|---|---:|---:|---:|---|
| pool | train_HL380 | reverse-benefit | +0.4036 | +0.1936 | 0.480 | 否 |
| heldout | HL | reverse-benefit | +0.1571 | +0.0499 | 0.318 | 否 |
| teacher | HL | reverse-benefit | -0.0468 | +0.0354 | -0.755 | 是 |
| pool | train_LH380 | benefit-reverse | +0.2025 | +0.2003 | 0.989 | 否 |
| heldout | LH | benefit-reverse | +0.2774 | +0.0735 | 0.265 | 否 |
| teacher | LH | benefit-reverse | +0.2454 | +0.0504 | 0.205 | 否 |

## 6. 单臂增益的保留（同象限、同 metric）

每格 = mixed arm 的 Δ ÷ joint4 单 loss 参考臂在同一批/同一象限位置上的 Δ。>1 表示混合训练比单臂在该 metric 上更强；<1 表示保留比例。

| dataset | subset | mixed arm | metric | ref arm | mixed Δ | ref Δ | ratio |
|---|---|---|---|---|---:|---:|---:|
| pool | train_HL380 | benefit | rkl | hl_rkl | +2.4725 | +2.4440 | 1.012 |
| pool | train_HL380 | benefit | rkl | hl_fkl | +2.4725 | +2.5055 | 0.987 |
| pool | train_HL380 | benefit | fkl | hl_fkl | +1.8622 | +2.0235 | 0.920 |
| pool | train_HL380 | benefit | fkl | hl_rkl | +1.8622 | +1.6815 | 1.108 |
| pool | train_HL380 | reverse | rkl | hl_rkl | +2.5060 | +2.4440 | 1.025 |
| pool | train_HL380 | reverse | rkl | hl_fkl | +2.5060 | +2.5055 | 1.000 |
| pool | train_HL380 | reverse | fkl | hl_fkl | +2.0223 | +2.0235 | 0.999 |
| pool | train_HL380 | reverse | fkl | hl_rkl | +2.0223 | +1.6815 | 1.203 |
| pool | train_HL380 | half | rkl | hl_rkl | +2.4842 | +2.4440 | 1.016 |
| pool | train_HL380 | half | rkl | hl_fkl | +2.4842 | +2.5055 | 0.991 |
| pool | train_HL380 | half | fkl | hl_fkl | +1.9026 | +2.0235 | 0.940 |
| pool | train_HL380 | half | fkl | hl_rkl | +1.9026 | +1.6815 | 1.132 |
| pool | train_HL380 | double_fkl | rkl | hl_rkl | +2.5060 | +2.4440 | 1.025 |
| pool | train_HL380 | double_fkl | rkl | hl_fkl | +2.5060 | +2.5055 | 1.000 |
| pool | train_HL380 | double_fkl | fkl | hl_fkl | +2.0266 | +2.0235 | 1.002 |
| pool | train_HL380 | double_fkl | fkl | hl_rkl | +2.0266 | +1.6815 | 1.205 |
| pool | train_HL380 | lh_rule | rkl | hl_rkl | +2.5066 | +2.4440 | 1.026 |
| pool | train_HL380 | lh_rule | rkl | hl_fkl | +2.5066 | +2.5055 | 1.000 |
| pool | train_HL380 | lh_rule | fkl | hl_fkl | +2.0256 | +2.0235 | 1.001 |
| pool | train_HL380 | lh_rule | fkl | hl_rkl | +2.0256 | +1.6815 | 1.205 |
| pool | train_HL380 | lh_rule_rev | rkl | hl_rkl | +2.5059 | +2.4440 | 1.025 |
| pool | train_HL380 | lh_rule_rev | rkl | hl_fkl | +2.5059 | +2.5055 | 1.000 |
| pool | train_HL380 | lh_rule_rev | fkl | hl_fkl | +2.0241 | +2.0235 | 1.000 |
| pool | train_HL380 | lh_rule_rev | fkl | hl_rkl | +2.0241 | +1.6815 | 1.204 |
| pool | train_HL380 | lh_rand_s1 | rkl | hl_rkl | +2.5065 | +2.4440 | 1.026 |
| pool | train_HL380 | lh_rand_s1 | rkl | hl_fkl | +2.5065 | +2.5055 | 1.000 |
| pool | train_HL380 | lh_rand_s1 | fkl | hl_fkl | +2.0250 | +2.0235 | 1.001 |
| pool | train_HL380 | lh_rand_s1 | fkl | hl_rkl | +2.0250 | +1.6815 | 1.204 |
| pool | train_HL380 | lh_rand_s2 | rkl | hl_rkl | +2.5060 | +2.4440 | 1.025 |
| pool | train_HL380 | lh_rand_s2 | rkl | hl_fkl | +2.5060 | +2.5055 | 1.000 |
| pool | train_HL380 | lh_rand_s2 | fkl | hl_fkl | +2.0249 | +2.0235 | 1.001 |
| pool | train_HL380 | lh_rand_s2 | fkl | hl_rkl | +2.0249 | +1.6815 | 1.204 |
| pool | train_HL380 | lh_rand_s3 | rkl | hl_rkl | +2.5063 | +2.4440 | 1.026 |
| pool | train_HL380 | lh_rand_s3 | rkl | hl_fkl | +2.5063 | +2.5055 | 1.000 |
| pool | train_HL380 | lh_rand_s3 | fkl | hl_fkl | +2.0249 | +2.0235 | 1.001 |
| pool | train_HL380 | lh_rand_s3 | fkl | hl_rkl | +2.0249 | +1.6815 | 1.204 |
| pool | train_HL380 | sum_rkl_fkl | rkl | hl_rkl | +2.5150 | +2.4440 | 1.029 |
| pool | train_HL380 | sum_rkl_fkl | rkl | hl_fkl | +2.5150 | +2.5055 | 1.004 |
| pool | train_HL380 | sum_rkl_fkl | fkl | hl_fkl | +2.0202 | +2.0235 | 0.998 |
| pool | train_HL380 | sum_rkl_fkl | fkl | hl_rkl | +2.0202 | +1.6815 | 1.201 |
| heldout | HL | benefit | rkl | hl_rkl | +0.8592 | +0.9055 | 0.949 |
| heldout | HL | benefit | rkl | hl_fkl | +0.8592 | +0.8909 | 0.964 |
| heldout | HL | benefit | fkl | hl_fkl | +0.3703 | +0.4054 | 0.913 |
| heldout | HL | benefit | fkl | hl_rkl | +0.3703 | +0.2337 | 1.585 |
| heldout | HL | reverse | rkl | hl_rkl | +0.8843 | +0.9055 | 0.977 |
| heldout | HL | reverse | rkl | hl_fkl | +0.8843 | +0.8909 | 0.993 |
| heldout | HL | reverse | fkl | hl_fkl | +0.3951 | +0.4054 | 0.975 |
| heldout | HL | reverse | fkl | hl_rkl | +0.3951 | +0.2337 | 1.691 |
| heldout | HL | half | rkl | hl_rkl | +0.8738 | +0.9055 | 0.965 |
| heldout | HL | half | rkl | hl_fkl | +0.8738 | +0.8909 | 0.981 |
| heldout | HL | half | fkl | hl_fkl | +0.3824 | +0.4054 | 0.943 |
| heldout | HL | half | fkl | hl_rkl | +0.3824 | +0.2337 | 1.637 |
| heldout | HL | double_fkl | rkl | hl_rkl | +0.8362 | +0.9055 | 0.923 |
| heldout | HL | double_fkl | rkl | hl_fkl | +0.8362 | +0.8909 | 0.939 |
| heldout | HL | double_fkl | fkl | hl_fkl | +0.4030 | +0.4054 | 0.994 |
| heldout | HL | double_fkl | fkl | hl_rkl | +0.4030 | +0.2337 | 1.725 |
| heldout | HL | lh_rule | rkl | hl_rkl | +0.8557 | +0.9055 | 0.945 |
| heldout | HL | lh_rule | rkl | hl_fkl | +0.8557 | +0.8909 | 0.961 |
| heldout | HL | lh_rule | fkl | hl_fkl | +0.3960 | +0.4054 | 0.977 |
| heldout | HL | lh_rule | fkl | hl_rkl | +0.3960 | +0.2337 | 1.695 |
| heldout | HL | lh_rule_rev | rkl | hl_rkl | +0.8620 | +0.9055 | 0.952 |
| heldout | HL | lh_rule_rev | rkl | hl_fkl | +0.8620 | +0.8909 | 0.968 |
| heldout | HL | lh_rule_rev | fkl | hl_fkl | +0.4013 | +0.4054 | 0.990 |
| heldout | HL | lh_rule_rev | fkl | hl_rkl | +0.4013 | +0.2337 | 1.717 |
| heldout | HL | lh_rand_s1 | rkl | hl_rkl | +0.8601 | +0.9055 | 0.950 |
| heldout | HL | lh_rand_s1 | rkl | hl_fkl | +0.8601 | +0.8909 | 0.965 |
| heldout | HL | lh_rand_s1 | fkl | hl_fkl | +0.3998 | +0.4054 | 0.986 |
| heldout | HL | lh_rand_s1 | fkl | hl_rkl | +0.3998 | +0.2337 | 1.711 |
| heldout | HL | lh_rand_s2 | rkl | hl_rkl | +0.8585 | +0.9055 | 0.948 |
| heldout | HL | lh_rand_s2 | rkl | hl_fkl | +0.8585 | +0.8909 | 0.964 |
| heldout | HL | lh_rand_s2 | fkl | hl_fkl | +0.3982 | +0.4054 | 0.982 |
| heldout | HL | lh_rand_s2 | fkl | hl_rkl | +0.3982 | +0.2337 | 1.704 |
| heldout | HL | lh_rand_s3 | rkl | hl_rkl | +0.8558 | +0.9055 | 0.945 |
| heldout | HL | lh_rand_s3 | rkl | hl_fkl | +0.8558 | +0.8909 | 0.961 |
| heldout | HL | lh_rand_s3 | fkl | hl_fkl | +0.3948 | +0.4054 | 0.974 |
| heldout | HL | lh_rand_s3 | fkl | hl_rkl | +0.3948 | +0.2337 | 1.690 |
| heldout | HL | sum_rkl_fkl | rkl | hl_rkl | +0.8721 | +0.9055 | 0.963 |
| heldout | HL | sum_rkl_fkl | rkl | hl_fkl | +0.8721 | +0.8909 | 0.979 |
| heldout | HL | sum_rkl_fkl | fkl | hl_fkl | +0.3844 | +0.4054 | 0.948 |
| heldout | HL | sum_rkl_fkl | fkl | hl_rkl | +0.3844 | +0.2337 | 1.645 |
| teacher | HL | benefit | rkl | hl_rkl | +0.1703 | +0.3842 | 0.443 |
| teacher | HL | benefit | rkl | hl_fkl | +0.1703 | +0.2373 | 0.717 |
| teacher | HL | benefit | fkl | hl_fkl | -0.0004 | +0.0312 | -0.012 |
| teacher | HL | benefit | fkl | hl_rkl | -0.0004 | -0.0689 | 0.005 |
| teacher | HL | reverse | rkl | hl_rkl | +0.2016 | +0.3842 | 0.525 |
| teacher | HL | reverse | rkl | hl_fkl | +0.2016 | +0.2373 | 0.850 |
| teacher | HL | reverse | fkl | hl_fkl | +0.0037 | +0.0312 | 0.117 |
| teacher | HL | reverse | fkl | hl_rkl | +0.0037 | -0.0689 | -0.053 |
| teacher | HL | half | rkl | hl_rkl | +0.1883 | +0.3842 | 0.490 |
| teacher | HL | half | rkl | hl_fkl | +0.1883 | +0.2373 | 0.794 |
| teacher | HL | half | fkl | hl_fkl | +0.0018 | +0.0312 | 0.058 |
| teacher | HL | half | fkl | hl_rkl | +0.0018 | -0.0689 | -0.026 |
| teacher | HL | double_fkl | rkl | hl_rkl | +0.1259 | +0.3842 | 0.328 |
| teacher | HL | double_fkl | rkl | hl_fkl | +0.1259 | +0.2373 | 0.531 |
| teacher | HL | double_fkl | fkl | hl_fkl | +0.0143 | +0.0312 | 0.458 |
| teacher | HL | double_fkl | fkl | hl_rkl | +0.0143 | -0.0689 | -0.207 |
| teacher | HL | lh_rule | rkl | hl_rkl | +0.1574 | +0.3842 | 0.410 |
| teacher | HL | lh_rule | rkl | hl_fkl | +0.1574 | +0.2373 | 0.663 |
| teacher | HL | lh_rule | fkl | hl_fkl | +0.0122 | +0.0312 | 0.391 |
| teacher | HL | lh_rule | fkl | hl_rkl | +0.0122 | -0.0689 | -0.177 |
| teacher | HL | lh_rule_rev | rkl | hl_rkl | +0.1604 | +0.3842 | 0.417 |
| teacher | HL | lh_rule_rev | rkl | hl_fkl | +0.1604 | +0.2373 | 0.676 |
| teacher | HL | lh_rule_rev | fkl | hl_fkl | +0.0071 | +0.0312 | 0.229 |
| teacher | HL | lh_rule_rev | fkl | hl_rkl | +0.0071 | -0.0689 | -0.103 |
| teacher | HL | lh_rand_s1 | rkl | hl_rkl | +0.1633 | +0.3842 | 0.425 |
| teacher | HL | lh_rand_s1 | rkl | hl_fkl | +0.1633 | +0.2373 | 0.688 |
| teacher | HL | lh_rand_s1 | fkl | hl_fkl | +0.0104 | +0.0312 | 0.332 |
| teacher | HL | lh_rand_s1 | fkl | hl_rkl | +0.0104 | -0.0689 | -0.150 |
| teacher | HL | lh_rand_s2 | rkl | hl_rkl | +0.1686 | +0.3842 | 0.439 |
| teacher | HL | lh_rand_s2 | rkl | hl_fkl | +0.1686 | +0.2373 | 0.711 |
| teacher | HL | lh_rand_s2 | fkl | hl_fkl | +0.0116 | +0.0312 | 0.371 |
| teacher | HL | lh_rand_s2 | fkl | hl_rkl | +0.0116 | -0.0689 | -0.168 |
| teacher | HL | lh_rand_s3 | rkl | hl_rkl | +0.1618 | +0.3842 | 0.421 |
| teacher | HL | lh_rand_s3 | rkl | hl_fkl | +0.1618 | +0.2373 | 0.682 |
| teacher | HL | lh_rand_s3 | fkl | hl_fkl | +0.0105 | +0.0312 | 0.338 |
| teacher | HL | lh_rand_s3 | fkl | hl_rkl | +0.0105 | -0.0689 | -0.153 |
| teacher | HL | sum_rkl_fkl | rkl | hl_rkl | +0.1831 | +0.3842 | 0.477 |
| teacher | HL | sum_rkl_fkl | rkl | hl_fkl | +0.1831 | +0.2373 | 0.772 |
| teacher | HL | sum_rkl_fkl | fkl | hl_fkl | +0.0022 | +0.0312 | 0.072 |
| teacher | HL | sum_rkl_fkl | fkl | hl_rkl | +0.0022 | -0.0689 | -0.033 |
| pool | train_LH380 | benefit | rkl | lh_rkl | +2.0169 | +1.9930 | 1.012 |
| pool | train_LH380 | benefit | rkl | lh_fkl | +2.0169 | +2.0173 | 1.000 |
| pool | train_LH380 | benefit | fkl | lh_fkl | +3.5464 | +3.5529 | 0.998 |
| pool | train_LH380 | benefit | fkl | lh_rkl | +3.5464 | +3.3746 | 1.051 |
| pool | train_LH380 | reverse | rkl | lh_rkl | +1.9910 | +1.9930 | 0.999 |
| pool | train_LH380 | reverse | rkl | lh_fkl | +1.9910 | +2.0173 | 0.987 |
| pool | train_LH380 | reverse | fkl | lh_fkl | +3.3720 | +3.5529 | 0.949 |
| pool | train_LH380 | reverse | fkl | lh_rkl | +3.3720 | +3.3746 | 0.999 |
| pool | train_LH380 | half | rkl | lh_rkl | +2.0119 | +1.9930 | 1.009 |
| pool | train_LH380 | half | rkl | lh_fkl | +2.0119 | +2.0173 | 0.997 |
| pool | train_LH380 | half | fkl | lh_fkl | +3.4874 | +3.5529 | 0.982 |
| pool | train_LH380 | half | fkl | lh_rkl | +3.4874 | +3.3746 | 1.033 |
| pool | train_LH380 | double_fkl | rkl | lh_rkl | +2.0210 | +1.9930 | 1.014 |
| pool | train_LH380 | double_fkl | rkl | lh_fkl | +2.0210 | +2.0173 | 1.002 |
| pool | train_LH380 | double_fkl | fkl | lh_fkl | +3.5545 | +3.5529 | 1.000 |
| pool | train_LH380 | double_fkl | fkl | lh_rkl | +3.5545 | +3.3746 | 1.053 |
| pool | train_LH380 | lh_rule | rkl | lh_rkl | +2.0192 | +1.9930 | 1.013 |
| pool | train_LH380 | lh_rule | rkl | lh_fkl | +2.0192 | +2.0173 | 1.001 |
| pool | train_LH380 | lh_rule | fkl | lh_fkl | +3.5268 | +3.5529 | 0.993 |
| pool | train_LH380 | lh_rule | fkl | lh_rkl | +3.5268 | +3.3746 | 1.045 |
| pool | train_LH380 | lh_rule_rev | rkl | lh_rkl | +2.0014 | +1.9930 | 1.004 |
| pool | train_LH380 | lh_rule_rev | rkl | lh_fkl | +2.0014 | +2.0173 | 0.992 |
| pool | train_LH380 | lh_rule_rev | fkl | lh_fkl | +3.4332 | +3.5529 | 0.966 |
| pool | train_LH380 | lh_rule_rev | fkl | lh_rkl | +3.4332 | +3.3746 | 1.017 |
| pool | train_LH380 | lh_rand_s1 | rkl | lh_rkl | +2.0103 | +1.9930 | 1.009 |
| pool | train_LH380 | lh_rand_s1 | rkl | lh_fkl | +2.0103 | +2.0173 | 0.997 |
| pool | train_LH380 | lh_rand_s1 | fkl | lh_fkl | +3.4760 | +3.5529 | 0.978 |
| pool | train_LH380 | lh_rand_s1 | fkl | lh_rkl | +3.4760 | +3.3746 | 1.030 |
| pool | train_LH380 | lh_rand_s2 | rkl | lh_rkl | +2.0073 | +1.9930 | 1.007 |
| pool | train_LH380 | lh_rand_s2 | rkl | lh_fkl | +2.0073 | +2.0173 | 0.995 |
| pool | train_LH380 | lh_rand_s2 | fkl | lh_fkl | +3.4660 | +3.5529 | 0.976 |
| pool | train_LH380 | lh_rand_s2 | fkl | lh_rkl | +3.4660 | +3.3746 | 1.027 |
| pool | train_LH380 | lh_rand_s3 | rkl | lh_rkl | +2.0110 | +1.9930 | 1.009 |
| pool | train_LH380 | lh_rand_s3 | rkl | lh_fkl | +2.0110 | +2.0173 | 0.997 |
| pool | train_LH380 | lh_rand_s3 | fkl | lh_fkl | +3.4800 | +3.5529 | 0.979 |
| pool | train_LH380 | lh_rand_s3 | fkl | lh_rkl | +3.4800 | +3.3746 | 1.031 |
| pool | train_LH380 | sum_rkl_fkl | rkl | lh_rkl | +2.0277 | +1.9930 | 1.017 |
| pool | train_LH380 | sum_rkl_fkl | rkl | lh_fkl | +2.0277 | +2.0173 | 1.005 |
| pool | train_LH380 | sum_rkl_fkl | fkl | lh_fkl | +3.5381 | +3.5529 | 0.996 |
| pool | train_LH380 | sum_rkl_fkl | fkl | lh_rkl | +3.5381 | +3.3746 | 1.048 |
| heldout | LH | benefit | rkl | lh_rkl | +0.5300 | +0.5580 | 0.950 |
| heldout | LH | benefit | rkl | lh_fkl | +0.5300 | +0.5797 | 0.914 |
| heldout | LH | benefit | fkl | lh_fkl | +1.9129 | +2.1417 | 0.893 |
| heldout | LH | benefit | fkl | lh_rkl | +1.9129 | +1.8859 | 1.014 |
| heldout | LH | reverse | rkl | lh_rkl | +0.5282 | +0.5580 | 0.947 |
| heldout | LH | reverse | rkl | lh_fkl | +0.5282 | +0.5797 | 0.911 |
| heldout | LH | reverse | fkl | lh_fkl | +1.8412 | +2.1417 | 0.860 |
| heldout | LH | reverse | fkl | lh_rkl | +1.8412 | +1.8859 | 0.976 |
| heldout | LH | half | rkl | lh_rkl | +0.5330 | +0.5580 | 0.955 |
| heldout | LH | half | rkl | lh_fkl | +0.5330 | +0.5797 | 0.920 |
| heldout | LH | half | fkl | lh_fkl | +1.8897 | +2.1417 | 0.882 |
| heldout | LH | half | fkl | lh_rkl | +1.8897 | +1.8859 | 1.002 |
| heldout | LH | double_fkl | rkl | lh_rkl | +0.5427 | +0.5580 | 0.972 |
| heldout | LH | double_fkl | rkl | lh_fkl | +0.5427 | +0.5797 | 0.936 |
| heldout | LH | double_fkl | fkl | lh_fkl | +2.0173 | +2.1417 | 0.942 |
| heldout | LH | double_fkl | fkl | lh_rkl | +2.0173 | +1.8859 | 1.070 |
| heldout | LH | lh_rule | rkl | lh_rkl | +0.5397 | +0.5580 | 0.967 |
| heldout | LH | lh_rule | rkl | lh_fkl | +0.5397 | +0.5797 | 0.931 |
| heldout | LH | lh_rule | fkl | lh_fkl | +1.9607 | +2.1417 | 0.915 |
| heldout | LH | lh_rule | fkl | lh_rkl | +1.9607 | +1.8859 | 1.040 |
| heldout | LH | lh_rule_rev | rkl | lh_rkl | +0.5401 | +0.5580 | 0.968 |
| heldout | LH | lh_rule_rev | rkl | lh_fkl | +0.5401 | +0.5797 | 0.932 |
| heldout | LH | lh_rule_rev | fkl | lh_fkl | +1.9307 | +2.1417 | 0.901 |
| heldout | LH | lh_rule_rev | fkl | lh_rkl | +1.9307 | +1.8859 | 1.024 |
| heldout | LH | lh_rand_s1 | rkl | lh_rkl | +0.5393 | +0.5580 | 0.966 |
| heldout | LH | lh_rand_s1 | rkl | lh_fkl | +0.5393 | +0.5797 | 0.930 |
| heldout | LH | lh_rand_s1 | fkl | lh_fkl | +1.9473 | +2.1417 | 0.909 |
| heldout | LH | lh_rand_s1 | fkl | lh_rkl | +1.9473 | +1.8859 | 1.033 |
| heldout | LH | lh_rand_s2 | rkl | lh_rkl | +0.5385 | +0.5580 | 0.965 |
| heldout | LH | lh_rand_s2 | rkl | lh_fkl | +0.5385 | +0.5797 | 0.929 |
| heldout | LH | lh_rand_s2 | fkl | lh_fkl | +1.9326 | +2.1417 | 0.902 |
| heldout | LH | lh_rand_s2 | fkl | lh_rkl | +1.9326 | +1.8859 | 1.025 |
| heldout | LH | lh_rand_s3 | rkl | lh_rkl | +0.5381 | +0.5580 | 0.964 |
| heldout | LH | lh_rand_s3 | rkl | lh_fkl | +0.5381 | +0.5797 | 0.928 |
| heldout | LH | lh_rand_s3 | fkl | lh_fkl | +1.9399 | +2.1417 | 0.906 |
| heldout | LH | lh_rand_s3 | fkl | lh_rkl | +1.9399 | +1.8859 | 1.029 |
| heldout | LH | sum_rkl_fkl | rkl | lh_rkl | +0.5341 | +0.5580 | 0.957 |
| heldout | LH | sum_rkl_fkl | rkl | lh_fkl | +0.5341 | +0.5797 | 0.921 |
| heldout | LH | sum_rkl_fkl | fkl | lh_fkl | +1.9012 | +2.1417 | 0.888 |
| heldout | LH | sum_rkl_fkl | fkl | lh_rkl | +1.9012 | +1.8859 | 1.008 |
| teacher | LH | benefit | rkl | lh_rkl | +0.1175 | +0.1302 | 0.902 |
| teacher | LH | benefit | rkl | lh_fkl | +0.1175 | +0.1267 | 0.927 |
| teacher | LH | benefit | fkl | lh_fkl | +0.3565 | +0.5685 | 0.627 |
| teacher | LH | benefit | fkl | lh_rkl | +0.3565 | +0.3197 | 1.115 |
| teacher | LH | reverse | rkl | lh_rkl | +0.1221 | +0.1302 | 0.938 |
| teacher | LH | reverse | rkl | lh_fkl | +0.1221 | +0.1267 | 0.964 |
| teacher | LH | reverse | fkl | lh_fkl | +0.3015 | +0.5685 | 0.530 |
| teacher | LH | reverse | fkl | lh_rkl | +0.3015 | +0.3197 | 0.943 |
| teacher | LH | half | rkl | lh_rkl | +0.1192 | +0.1302 | 0.916 |
| teacher | LH | half | rkl | lh_fkl | +0.1192 | +0.1267 | 0.941 |
| teacher | LH | half | fkl | lh_fkl | +0.3275 | +0.5685 | 0.576 |
| teacher | LH | half | fkl | lh_rkl | +0.3275 | +0.3197 | 1.025 |
| teacher | LH | double_fkl | rkl | lh_rkl | +0.1214 | +0.1302 | 0.933 |
| teacher | LH | double_fkl | rkl | lh_fkl | +0.1214 | +0.1267 | 0.958 |
| teacher | LH | double_fkl | fkl | lh_fkl | +0.4594 | +0.5685 | 0.808 |
| teacher | LH | double_fkl | fkl | lh_rkl | +0.4594 | +0.3197 | 1.437 |
| teacher | LH | lh_rule | rkl | lh_rkl | +0.1210 | +0.1302 | 0.929 |
| teacher | LH | lh_rule | rkl | lh_fkl | +0.1210 | +0.1267 | 0.955 |
| teacher | LH | lh_rule | fkl | lh_fkl | +0.4026 | +0.5685 | 0.708 |
| teacher | LH | lh_rule | fkl | lh_rkl | +0.4026 | +0.3197 | 1.259 |
| teacher | LH | lh_rule_rev | rkl | lh_rkl | +0.1243 | +0.1302 | 0.955 |
| teacher | LH | lh_rule_rev | rkl | lh_fkl | +0.1243 | +0.1267 | 0.981 |
| teacher | LH | lh_rule_rev | fkl | lh_fkl | +0.3851 | +0.5685 | 0.677 |
| teacher | LH | lh_rule_rev | fkl | lh_rkl | +0.3851 | +0.3197 | 1.205 |
| teacher | LH | lh_rand_s1 | rkl | lh_rkl | +0.1235 | +0.1302 | 0.948 |
| teacher | LH | lh_rand_s1 | rkl | lh_fkl | +0.1235 | +0.1267 | 0.974 |
| teacher | LH | lh_rand_s1 | fkl | lh_fkl | +0.3905 | +0.5685 | 0.687 |
| teacher | LH | lh_rand_s1 | fkl | lh_rkl | +0.3905 | +0.3197 | 1.222 |
| teacher | LH | lh_rand_s2 | rkl | lh_rkl | +0.1236 | +0.1302 | 0.949 |
| teacher | LH | lh_rand_s2 | rkl | lh_fkl | +0.1236 | +0.1267 | 0.975 |
| teacher | LH | lh_rand_s2 | fkl | lh_fkl | +0.3846 | +0.5685 | 0.676 |
| teacher | LH | lh_rand_s2 | fkl | lh_rkl | +0.3846 | +0.3197 | 1.203 |
| teacher | LH | lh_rand_s3 | rkl | lh_rkl | +0.1234 | +0.1302 | 0.948 |
| teacher | LH | lh_rand_s3 | rkl | lh_fkl | +0.1234 | +0.1267 | 0.974 |
| teacher | LH | lh_rand_s3 | fkl | lh_fkl | +0.3957 | +0.5685 | 0.696 |
| teacher | LH | lh_rand_s3 | fkl | lh_rkl | +0.3957 | +0.3197 | 1.238 |
| teacher | LH | sum_rkl_fkl | rkl | lh_rkl | +0.1205 | +0.1302 | 0.926 |
| teacher | LH | sum_rkl_fkl | rkl | lh_fkl | +0.1205 | +0.1267 | 0.951 |
| teacher | LH | sum_rkl_fkl | fkl | lh_fkl | +0.3421 | +0.5685 | 0.602 |
| teacher | LH | sum_rkl_fkl | fkl | lh_rkl | +0.3421 | +0.3197 | 1.070 |

## 7. 判读要点

- **benefit − reverse**：两个象限同时交换方向的净差。local 排序清楚，但总体由 HH/LL 的贡献决定；见第 4 节。
- **double_fkl − benefit**：只改 HL（RKL→FKL），LH 固定 FKL。回答“teacher HL 的反号在固定 LH 后是否还成立”。
- **double_fkl − reverse**：只改 LH（RKL→FKL），HL 固定 FKL。回答“能否拿回 LH 的局部收益，同时保住 reverse 的 teacher 总体优势”。
- **lh_rule − lh_rule_rev**：固定 HL=FKL，只改 LH 内部的规则方向；检验 `p_T(学生 top-1)` 是否能预测 RKL 的跨象限收益。
- **lh_rule − double_fkl / lh_rule − reverse**：第二轮规则相对两个基线（teacher LL/HL 损失 vs 学生 heldout 收益）。
- **benefit − half / half − reverse**：随机各半的插值对照。
- 方向净差的保留（第 5 节）是混合臂净差相对单臂净差的比例；它不区分本象限换 loss 与另一象限迁移。
- heldout / teacher 是独立泛化；pool in-sample 只作拟合检查。teacher 的幅度通常远小于 student 轨迹。
- 混合臂只在每个象限训练 380 个点（单臂是 760），所以与单臂的比较同时包含“位置减半”和“两象限共同更新”两个因素。

产物：`per_arm.csv`、`contrasts.csv`、`retention.csv`、`quadrant_contrib.csv`、`direction_retention.csv`、`summary.json`。
