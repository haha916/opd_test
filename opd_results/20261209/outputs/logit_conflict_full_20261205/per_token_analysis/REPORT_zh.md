# 逐 token RKL/FKL 冲突分析（全量重跑版）

数据：`outputs/logit_conflict_full_20261205/` 各 spec 的 per_token.csv（区域来源 {"p2_hh_all": 4472, "p2_ll_all": 9363, "p0_lh": 2882, "p2_hl": 2246, "p1_hh": 999}），共 18963 位置、121181 行冲突 token。

## 1. 冲突 token 的类别构成（文风 vs 内容）

| stratum | n_rows | english | punct | digit | latex/symbol | chinese | whitespace | other |
|---|---|---|---|---|---|---|---|---|
| HH|match=0|other | 31490 | 44.7% | 9.7% | 1.3% | 9.7% | 33.0% | 1.5% | 0.0% |
| HH|match=1|other | 6375 | 45.9% | 9.8% | 1.2% | 11.4% | 29.1% | 2.6% | 0.0% |
| HL|match=0|other | 12779 | 51.7% | 12.2% | 5.2% | 15.4% | 12.8% | 2.7% | 0.0% |
| HL|match=0|trained | 4403 | 52.7% | 6.5% | 8.2% | 13.2% | 16.2% | 3.1% | 0.0% |
| HL|match=1|other | 4197 | 50.9% | 13.3% | 2.1% | 13.8% | 17.0% | 2.8% | 0.0% |
| HL|match=1|trained | 286 | 65.2% | 5.4% | 2.3% | 0.1% | 27.1% | 0.0% | 0.0% |
| LH|match=0|other | 7783 | 48.5% | 16.4% | 2.2% | 17.2% | 12.8% | 3.0% | 0.0% |
| LH|match=0|trained | 1870 | 46.7% | 18.0% | 0.0% | 25.9% | 9.2% | 0.2% | 0.0% |
| LH|match=1|other | 1927 | 54.4% | 15.3% | 0.6% | 18.4% | 9.0% | 2.3% | 0.0% |
| LH|match=1|trained | 276 | 46.1% | 19.7% | 2.6% | 19.0% | 12.5% | 0.1% | 0.0% |
| LL|match=0|other | 41528 | 44.9% | 11.1% | 6.2% | 27.0% | 6.8% | 3.9% | 0.0% |
| LL|match=1|other | 8267 | 46.3% | 11.6% | 4.2% | 28.0% | 6.6% | 3.3% | 0.0% |

（单元格 = 该类别冲突 token 的 pS 质量占比）

## 2. 反号带条件与力不对称（逐 token）

| stratum | 反号带占比(lr+1<c) | median lr | median c | pS>pT 占比 | median \|gzR\|/\|gzF\| | RKL 主导(>2x) | FKL 主导(<0.5x) | median relforce |
|---|---|---|---|---|---|---|---|---|
| HH|match=0|other | 100.0% | +0.96 | 3.216 | 100.0% | 1.92 | 48.7% | 16.8% | 0.001 |
| HH|match=1|other | 100.0% | +0.40 | 1.977 | 100.0% | 1.45 | 40.2% | 23.4% | 0.001 |
| HL|match=0|other | 100.0% | +1.65 | 4.359 | 100.0% | 2.06 | 51.1% | 14.7% | 0.000 |
| HL|match=0|trained | 100.0% | +2.11 | 5.323 | 100.0% | 2.35 | 55.9% | 11.9% | 0.000 |
| HL|match=1|other | 100.0% | +0.81 | 2.686 | 100.0% | 1.46 | 40.1% | 21.9% | 0.000 |
| HL|match=1|trained | 100.0% | +0.40 | 1.860 | 100.0% | 1.33 | 40.6% | 27.3% | 0.000 |
| LH|match=0|other | 100.0% | +0.89 | 3.393 | 100.0% | 2.52 | 57.1% | 14.2% | 0.000 |
| LH|match=0|trained | 100.0% | +1.08 | 3.895 | 100.0% | 2.65 | 57.7% | 12.7% | 0.000 |
| LH|match=1|other | 100.0% | +0.29 | 1.586 | 100.0% | 1.01 | 33.2% | 31.1% | 0.000 |
| LH|match=1|trained | 100.0% | +0.30 | 1.610 | 100.0% | 1.44 | 40.9% | 22.1% | 0.000 |
| LL|match=0|other | 100.0% | +1.72 | 5.217 | 100.0% | 2.95 | 62.1% | 11.3% | 0.000 |
| LL|match=1|other | 100.0% | +0.39 | 1.899 | 100.0% | 1.42 | 39.8% | 25.1% | 0.000 |

## 3. mass 排序 vs 按力加权排序的一致性

| stratum | n | Spearman(mass, mass_w) | 大赌注小力% | 小赌注大力% |
|---|---|---|---|---|
| HH|match=0|other | 3050 | 0.923 | 33.0% | 0.0% |
| HH|match=1|other | 1422 | 0.943 | 21.5% | 0.0% |
| HL|match=0|other | 942 | 0.952 | 28.7% | 0.0% |
| HL|match=0|trained | 287 | 0.949 | 25.1% | 0.0% |
| HL|match=1|other | 924 | 0.989 | 19.7% | 0.0% |
| HL|match=1|trained | 93 | 0.994 | 12.9% | 0.0% |
| LH|match=0|other | 1372 | 0.990 | 8.7% | 0.0% |
| LH|match=0|trained | 278 | 0.990 | 7.9% | 0.0% |
| LH|match=1|other | 1133 | 0.952 | 6.9% | 0.0% |
| LH|match=1|trained | 99 | 0.966 | 4.0% | 0.0% |
| LL|match=0|other | 4045 | 0.997 | 4.0% | 0.0% |
| LL|match=1|other | 5318 | 0.997 | 1.8% | 0.0% |

（大赌注小力 = mass_ps>0.1 且 mass_w<0.02；小赌注大力反之）

## 4. 跨 stratum 冲突 token 集重叠（top-50 Jaccard）

- HH|match=0|other × HH|match=1|other: Jaccard=0.49 (33/67)
- HH|match=0|other × LH|match=1|other: Jaccard=0.37 (27/73)
- LH|match=1|other × LL|match=1|other: Jaccard=0.37 (27/73)
- HL|match=0|other × LL|match=1|other: Jaccard=0.37 (27/73)
- LH|match=0|other × LH|match=1|other: Jaccard=0.35 (26/74)
- HH|match=1|other × LH|match=1|other: Jaccard=0.32 (24/76)
- HH|match=0|other × HL|match=0|other: Jaccard=0.30 (23/77)
- HL|match=0|other × LH|match=0|other: Jaccard=0.28 (22/78)
- HH|match=0|other × LL|match=1|other: Jaccard=0.28 (22/78)
- HH|match=1|other × LL|match=1|other: Jaccard=0.28 (22/78)

## 5. 最深冲突 token 示例（top 20 by pS·relforce）

| stratum | token | cat | pS | pT | lr | relforce | \|gzR\|/\|gzF\| |
|---|---|---|---|---|---|---|---|
| LL|match=1|other | `No` | english | 0.963 | 0.864 | +0.11 | 0.497 | 0.99 |
| LL|match=1|other | ` $` | latex/symbol | 0.974 | 0.798 | +0.20 | 0.488 | 0.95 |
| LL|match=1|other | `Try` | english | 0.946 | 0.857 | +0.10 | 0.494 | 1.03 |
| LL|match=0|other | ` 的` | chinese | 0.933 | 0.269 | +1.24 | 0.499 | 0.99 |
| LL|match=1|other | ` -` | latex/symbol | 0.931 | 0.437 | +0.76 | 0.500 | 1.00 |
| LL|match=1|other | ` EA` | english | 0.966 | 0.731 | +0.28 | 0.478 | 1.09 |
| LL|match=1|other | `’s` | english | 0.964 | 0.844 | +0.13 | 0.476 | 1.10 |
| LL|match=1|other | ` from` | english | 0.926 | 0.834 | +0.10 | 0.495 | 1.02 |
| LL|match=1|other | `Try` | english | 0.940 | 0.744 | +0.23 | 0.487 | 0.95 |
| LL|match=0|other | ` 的` | chinese | 0.916 | 0.438 | +0.74 | 0.498 | 1.01 |
| LL|match=1|other | `9` | digit | 0.961 | 0.837 | +0.14 | 0.472 | 1.12 |
| LL|match=1|other | ` 第` | chinese | 0.952 | 0.808 | +0.16 | 0.476 | 0.91 |
| LL|match=1|other | `Try` | english | 0.926 | 0.798 | +0.15 | 0.490 | 1.04 |
| LL|match=1|other | `**` | latex/symbol | 0.969 | 0.817 | +0.17 | 0.463 | 0.86 |
| LL|match=1|other | ` $` | latex/symbol | 0.909 | 0.787 | +0.14 | 0.492 | 1.03 |
| LH|match=1|other | ` is` | english | 0.886 | 0.521 | +0.53 | 0.499 | 1.01 |
| LL|match=1|other | `###` | punct | 0.956 | 0.822 | +0.15 | 0.459 | 1.18 |
| LL|match=1|other | ` such` | english | 0.899 | 0.677 | +0.28 | 0.488 | 0.95 |
| LL|match=0|other | `Total` | english | 0.892 | 0.460 | +0.66 | 0.490 | 0.96 |
| LH|match=1|other | ` can` | english | 0.897 | 0.613 | +0.38 | 0.487 | 0.95 |
