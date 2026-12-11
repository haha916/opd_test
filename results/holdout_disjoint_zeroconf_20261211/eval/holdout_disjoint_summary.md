# 换题 heldout 重评：zeroconf ext 两臂 + sumrf 锚点（新 vs 旧）

正 = 比 base 更接近 teacher。旧 = repl64（与训练共用 16 query，污染口径）；s600 旧行与本次被评权重相同，s200 行权重已删、仅作历史对照。

| arm | ΔRKL rest | ΔFKL rest | ΔJSD rest | ΔRKL bench | ΔFKL bench | ΔRKL pool | ΔFKL pool | 旧s600 ΔRKL/ΔFKL | 旧s200 ΔRKL/ΔFKL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zc_rkl_s600 | +21.4% | +24.5% | +15.8% | +22.7% | +24.9% | +17.5% | +19.1% | +27.5 / +33.7 | +26.6 / +33.1 |
| zc_fkl_s600 | +20.0% | +37.2% | +18.9% | +21.5% | +37.2% | +16.1% | +32.7% | +25.6 / +44.5 | +24.8 / +46.4 |
| sumrf | +20.8% | +32.3% | +18.3% | +22.9% | +31.4% | +15.9% | +28.0% | —（无同权重旧行） | +27.9 / +39.9（原件） |

pool = bench-pool（评测集 16 题 × 64 选 4），题目分布 ≠ DAPO 学生轨迹，量级偏低属分布效应；稳健性判据只用在 rest ↔ bench 两套学生轨迹集上。

base 绝对（restdisjoint16）：rkl 0.3989 / fkl 0.4712 / jsd 0.0585（103,774 pos）
base 绝对（bench-student）：rkl 0.4191 / fkl 0.4917（779,290 pos）
base 绝对（bench-pool）：rkl 0.3957 / fkl 0.4428 / jsd 0.0551（69,595 pos）
base 绝对（旧 repl64）：rkl 0.3560 / fkl 0.4359 / jsd 0.0524（122,159 pos）

**两套干净集互差**（|rest − bench|，判据 ≤3pp 视为稳健）：
- zc_rkl_s600 RKL: 1.3pp OK
- zc_rkl_s600 FKL: 0.3pp OK
- zc_fkl_s600 RKL: 1.5pp OK
- zc_fkl_s600 FKL: 0.0pp OK
- sumrf RKL: 2.1pp OK
- sumrf FKL: 1.0pp OK

**干净/污染量级比**（同权重 s600 旧行）：
- zc_rkl_s600 RKL: 0.78×（+27.5% → +21.4%）
- zc_rkl_s600 FKL: 0.73×（+33.7% → +24.5%）
- zc_fkl_s600 RKL: 0.78×（+25.6% → +20.0%）
- zc_fkl_s600 FKL: 0.84×（+44.5% → +37.2%）

**逐 bench**（bench-student，ΔRKL / ΔFKL）：

| arm | aime24 ΔRKL/ΔFKL | aime25 ΔRKL/ΔFKL | amc23 ΔRKL/ΔFKL |
|---|---:|---:|---:||
| zc_rkl_s600 | +23.7 / +26.7 | +22.7 / +24.4 | +21.4 / +23.1 |
| zc_fkl_s600 | +22.6 / +38.6 | +21.4 / +36.2 | +20.3 / +36.6 |
| sumrf | +23.9 / +32.7 | +23.3 / +30.5 | +21.0 / +30.7 |
