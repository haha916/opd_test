# 短步数选位实验 极细报告  flag=mass_lo_760

Δ = base − arm(正 = 更接近老师;负 = 该通道变差)。好/差 = Δ>0 / Δ<0 的位置比例;好均/差均 = 对应侧的条件均值。

## 四域总体

| arm | step | 域 | 通道 | n | 均值 | 中位 | P10 | P90 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_trained | rkl | 760 | +0.0305 | +0.0003 | -0.0394 | +0.0941 | 59.1% | 40.1% | +0.0733 | -0.0319 |
| rkl | 1 | pool_trained | fkl | 760 | +0.0127 | +0.0009 | -0.0527 | +0.0806 | 56.2% | 43.3% | +0.0511 | -0.0370 |
| rkl | 1 | pool_other | rkl | 86043 | +0.0021 | +0.0000 | -0.0012 | +0.0045 | 54.3% | 45.0% | +0.0124 | -0.0104 |
| rkl | 1 | pool_other | fkl | 86043 | +0.0020 | +0.0000 | -0.0023 | +0.0069 | 50.1% | 48.9% | +0.0130 | -0.0091 |
| rkl | 1 | heldout_student | rkl | 122159 | +0.0017 | +0.0000 | -0.0018 | +0.0048 | 53.3% | 46.1% | +0.0124 | -0.0106 |
| rkl | 1 | heldout_student | fkl | 122159 | +0.0013 | -0.0000 | -0.0040 | +0.0079 | 49.0% | 50.2% | +0.0128 | -0.0099 |
| rkl | 1 | heldout_teacher | rkl | 2204546 | +0.0018 | +0.0000 | -0.0105 | +0.0172 | 57.6% | 42.2% | +0.0163 | -0.0178 |
| rkl | 1 | heldout_teacher | fkl | 2204546 | +0.0003 | +0.0000 | -0.0079 | +0.0094 | 50.3% | 48.6% | +0.0103 | -0.0101 |
| rkl | 2 | pool_trained | rkl | 760 | +0.0589 | +0.0024 | -0.0222 | +0.1356 | 64.6% | 34.7% | +0.1042 | -0.0243 |
| rkl | 2 | pool_trained | fkl | 760 | +0.0239 | +0.0065 | -0.0493 | +0.1071 | 62.9% | 37.0% | +0.0607 | -0.0386 |
| rkl | 2 | pool_other | rkl | 86043 | +0.0042 | +0.0000 | -0.0006 | +0.0081 | 58.7% | 40.7% | +0.0145 | -0.0106 |
| rkl | 2 | pool_other | fkl | 86043 | +0.0032 | +0.0000 | -0.0020 | +0.0096 | 49.9% | 49.1% | +0.0155 | -0.0093 |
| rkl | 2 | heldout_student | rkl | 122159 | +0.0039 | +0.0000 | -0.0010 | +0.0083 | 57.3% | 42.2% | +0.0142 | -0.0102 |
| rkl | 2 | heldout_student | fkl | 122159 | +0.0027 | -0.0000 | -0.0033 | +0.0106 | 48.7% | 50.6% | +0.0156 | -0.0096 |
| rkl | 2 | heldout_teacher | rkl | 2204546 | +0.0038 | +0.0000 | -0.0082 | +0.0220 | 63.6% | 36.2% | +0.0169 | -0.0194 |
| rkl | 2 | heldout_teacher | fkl | 2204546 | +0.0006 | +0.0000 | -0.0076 | +0.0109 | 51.5% | 47.6% | +0.0109 | -0.0105 |
| rkl | 5 | pool_trained | rkl | 760 | +0.1278 | +0.0185 | -0.0137 | +0.2982 | 75.3% | 24.2% | +0.1765 | -0.0206 |
| rkl | 5 | pool_trained | fkl | 760 | +0.0567 | +0.0226 | -0.0458 | +0.1776 | 69.5% | 30.5% | +0.1003 | -0.0424 |
| rkl | 5 | pool_other | rkl | 86043 | +0.0116 | +0.0000 | -0.0002 | +0.0223 | 69.8% | 29.9% | +0.0223 | -0.0135 |
| rkl | 5 | pool_other | fkl | 86043 | +0.0069 | -0.0000 | -0.0024 | +0.0187 | 45.3% | 54.3% | +0.0277 | -0.0104 |
| rkl | 5 | heldout_student | rkl | 122159 | +0.0099 | +0.0000 | -0.0004 | +0.0212 | 66.9% | 32.8% | +0.0211 | -0.0129 |
| rkl | 5 | heldout_student | fkl | 122159 | +0.0062 | -0.0000 | -0.0041 | +0.0205 | 44.7% | 55.0% | +0.0274 | -0.0110 |
| rkl | 5 | heldout_teacher | rkl | 2204546 | +0.0093 | +0.0000 | -0.0050 | +0.0382 | 73.8% | 26.2% | +0.0216 | -0.0254 |
| rkl | 5 | heldout_teacher | fkl | 2204546 | +0.0014 | +0.0000 | -0.0090 | +0.0162 | 54.3% | 45.3% | +0.0136 | -0.0131 |
| fkl | 1 | pool_trained | rkl | 760 | +0.0139 | +0.0010 | -0.0471 | +0.0714 | 62.5% | 37.1% | +0.0447 | -0.0378 |
| fkl | 1 | pool_trained | fkl | 760 | +0.0442 | +0.0121 | -0.0289 | +0.1369 | 66.8% | 32.9% | +0.0777 | -0.0235 |
| fkl | 1 | pool_other | rkl | 86043 | +0.0015 | -0.0000 | -0.0030 | +0.0043 | 38.3% | 61.3% | +0.0181 | -0.0090 |
| fkl | 1 | pool_other | fkl | 86043 | +0.0087 | +0.0000 | -0.0005 | +0.0225 | 65.4% | 34.0% | +0.0177 | -0.0085 |
| fkl | 1 | heldout_student | rkl | 122159 | +0.0013 | -0.0000 | -0.0034 | +0.0048 | 41.0% | 58.7% | +0.0161 | -0.0090 |
| fkl | 1 | heldout_student | fkl | 122159 | +0.0082 | +0.0000 | -0.0007 | +0.0240 | 66.9% | 32.6% | +0.0168 | -0.0091 |
| fkl | 1 | heldout_teacher | rkl | 2204546 | -0.0010 | -0.0000 | -0.0181 | +0.0112 | 33.4% | 66.4% | +0.0243 | -0.0138 |
| fkl | 1 | heldout_teacher | fkl | 2204546 | +0.0025 | +0.0000 | -0.0065 | +0.0134 | 49.9% | 49.3% | +0.0132 | -0.0083 |
| fkl | 2 | pool_trained | rkl | 760 | +0.0224 | +0.0020 | -0.0501 | +0.0823 | 63.0% | 37.0% | +0.0572 | -0.0370 |
| fkl | 2 | pool_trained | fkl | 760 | +0.0779 | +0.0249 | -0.0202 | +0.2076 | 70.1% | 29.9% | +0.1208 | -0.0229 |
| fkl | 2 | pool_other | rkl | 86043 | +0.0028 | -0.0000 | -0.0040 | +0.0070 | 35.3% | 64.5% | +0.0240 | -0.0089 |
| fkl | 2 | pool_other | fkl | 86043 | +0.0162 | +0.0000 | -0.0004 | +0.0408 | 67.5% | 32.2% | +0.0273 | -0.0070 |
| fkl | 2 | heldout_student | rkl | 122159 | +0.0030 | -0.0000 | -0.0040 | +0.0083 | 38.8% | 61.0% | +0.0215 | -0.0088 |
| fkl | 2 | heldout_student | fkl | 122159 | +0.0161 | +0.0000 | -0.0003 | +0.0453 | 69.3% | 30.5% | +0.0265 | -0.0074 |
| fkl | 2 | heldout_teacher | rkl | 2204546 | -0.0016 | -0.0000 | -0.0226 | +0.0109 | 25.2% | 74.8% | +0.0343 | -0.0136 |
| fkl | 2 | heldout_teacher | fkl | 2204546 | +0.0049 | -0.0000 | -0.0061 | +0.0198 | 48.4% | 51.3% | +0.0178 | -0.0073 |
| fkl | 5 | pool_trained | rkl | 760 | +0.0522 | +0.0155 | -0.0574 | +0.1541 | 71.1% | 28.9% | +0.1017 | -0.0693 |
| fkl | 5 | pool_trained | fkl | 760 | +0.1940 | +0.0704 | -0.0161 | +0.4614 | 80.0% | 19.9% | +0.2498 | -0.0297 |
| fkl | 5 | pool_other | rkl | 86043 | +0.0069 | -0.0000 | -0.0103 | +0.0182 | 32.5% | 67.4% | +0.0469 | -0.0124 |
| fkl | 5 | pool_other | fkl | 86043 | +0.0389 | +0.0000 | -0.0010 | +0.0960 | 65.2% | 34.7% | +0.0632 | -0.0067 |
| fkl | 5 | heldout_student | rkl | 122159 | +0.0075 | -0.0000 | -0.0091 | +0.0218 | 36.6% | 63.4% | +0.0409 | -0.0118 |
| fkl | 5 | heldout_student | fkl | 122159 | +0.0391 | +0.0000 | -0.0007 | +0.1022 | 67.5% | 32.4% | +0.0611 | -0.0067 |
| fkl | 5 | heldout_teacher | rkl | 2204546 | -0.0047 | -0.0000 | -0.0428 | +0.0118 | 19.2% | 80.8% | +0.0569 | -0.0193 |
| fkl | 5 | heldout_teacher | fkl | 2204546 | +0.0113 | -0.0000 | -0.0093 | +0.0386 | 43.3% | 56.6% | +0.0358 | -0.0074 |

### pool_trained

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_trained | rkl | quad=HH | 190 | +0.0036 | 57.4% | 42.6% | +0.0231 | -0.0226 |
| rkl | 1 | pool_trained | fkl | quad=HH | 190 | +0.0054 | 51.6% | 48.4% | +0.0278 | -0.0185 |
| rkl | 1 | pool_trained | rkl | quad=HL | 190 | +0.0478 | 63.7% | 36.3% | +0.1040 | -0.0506 |
| rkl | 1 | pool_trained | fkl | quad=HL | 190 | +0.0155 | 62.1% | 37.9% | +0.0522 | -0.0446 |
| rkl | 1 | pool_trained | rkl | quad=LH | 190 | +0.0014 | 56.3% | 42.1% | +0.0112 | -0.0116 |
| rkl | 1 | pool_trained | fkl | quad=LH | 190 | +0.0105 | 52.1% | 47.9% | +0.0678 | -0.0519 |
| rkl | 1 | pool_trained | rkl | quad=LL | 190 | +0.0691 | 58.9% | 39.5% | +0.1483 | -0.0464 |
| rkl | 1 | pool_trained | fkl | quad=LL | 190 | +0.0194 | 58.9% | 38.9% | +0.0556 | -0.0344 |
| rkl | 1 | pool_trained | rkl | top1match=True | 418 | +0.0249 | 58.1% | 41.4% | +0.0632 | -0.0286 |
| rkl | 1 | pool_trained | fkl | top1match=True | 418 | +0.0077 | 55.7% | 43.5% | +0.0374 | -0.0301 |
| rkl | 1 | pool_trained | rkl | top1match=False | 342 | +0.0373 | 60.2% | 38.6% | +0.0852 | -0.0363 |
| rkl | 1 | pool_trained | fkl | top1match=False | 342 | +0.0188 | 56.7% | 43.0% | +0.0676 | -0.0455 |
| rkl | 2 | pool_trained | rkl | quad=HH | 190 | +0.0128 | 62.1% | 37.9% | +0.0332 | -0.0208 |
| rkl | 2 | pool_trained | fkl | quad=HH | 190 | +0.0061 | 51.6% | 48.4% | +0.0302 | -0.0195 |
| rkl | 2 | pool_trained | rkl | quad=HL | 190 | +0.0918 | 75.3% | 24.7% | +0.1349 | -0.0394 |
| rkl | 2 | pool_trained | fkl | quad=HL | 190 | +0.0407 | 77.4% | 22.6% | +0.0643 | -0.0399 |
| rkl | 2 | pool_trained | rkl | quad=LH | 190 | +0.0017 | 57.9% | 40.5% | +0.0108 | -0.0114 |
| rkl | 2 | pool_trained | fkl | quad=LH | 190 | +0.0223 | 60.0% | 40.0% | +0.0796 | -0.0637 |
| rkl | 2 | pool_trained | rkl | quad=LL | 190 | +0.1292 | 63.2% | 35.8% | +0.2229 | -0.0322 |
| rkl | 2 | pool_trained | fkl | quad=LL | 190 | +0.0267 | 62.6% | 36.8% | +0.0635 | -0.0355 |
| rkl | 2 | pool_trained | rkl | top1match=True | 418 | +0.0448 | 63.4% | 36.1% | +0.0827 | -0.0211 |
| rkl | 2 | pool_trained | fkl | top1match=True | 418 | +0.0125 | 60.3% | 39.7% | +0.0416 | -0.0317 |
| rkl | 2 | pool_trained | rkl | top1match=False | 342 | +0.0760 | 66.1% | 33.0% | +0.1293 | -0.0286 |
| rkl | 2 | pool_trained | fkl | top1match=False | 342 | +0.0379 | 66.1% | 33.6% | +0.0820 | -0.0485 |
| rkl | 5 | pool_trained | rkl | quad=HH | 190 | +0.0398 | 76.8% | 23.2% | +0.0579 | -0.0205 |
| rkl | 5 | pool_trained | fkl | quad=HH | 190 | +0.0201 | 62.1% | 37.9% | +0.0460 | -0.0223 |
| rkl | 5 | pool_trained | rkl | quad=HL | 190 | +0.2203 | 85.3% | 14.7% | +0.2657 | -0.0419 |
| rkl | 5 | pool_trained | fkl | quad=HL | 190 | +0.0925 | 83.7% | 16.3% | +0.1188 | -0.0427 |
| rkl | 5 | pool_trained | rkl | quad=LH | 190 | +0.0062 | 62.1% | 36.3% | +0.0179 | -0.0135 |
| rkl | 5 | pool_trained | fkl | quad=LH | 190 | +0.0516 | 57.4% | 42.6% | +0.1315 | -0.0560 |
| rkl | 5 | pool_trained | rkl | quad=LL | 190 | +0.2450 | 76.8% | 22.6% | +0.3242 | -0.0181 |
| rkl | 5 | pool_trained | fkl | quad=LL | 190 | +0.0627 | 74.7% | 25.3% | +0.1007 | -0.0494 |
| rkl | 5 | pool_trained | rkl | top1match=True | 418 | +0.0938 | 73.0% | 26.6% | +0.1349 | -0.0173 |
| rkl | 5 | pool_trained | fkl | top1match=True | 418 | +0.0290 | 66.0% | 34.0% | +0.0639 | -0.0387 |
| rkl | 5 | pool_trained | rkl | top1match=False | 342 | +0.1694 | 78.1% | 21.3% | +0.2239 | -0.0256 |
| rkl | 5 | pool_trained | fkl | top1match=False | 342 | +0.0906 | 73.7% | 26.3% | +0.1402 | -0.0482 |
| fkl | 1 | pool_trained | rkl | quad=HH | 190 | +0.0043 | 56.8% | 43.2% | +0.0279 | -0.0267 |
| fkl | 1 | pool_trained | fkl | quad=HH | 190 | +0.0147 | 68.4% | 31.6% | +0.0308 | -0.0203 |
| fkl | 1 | pool_trained | rkl | quad=HL | 190 | +0.0248 | 52.6% | 47.4% | +0.0853 | -0.0425 |
| fkl | 1 | pool_trained | fkl | quad=HL | 190 | +0.0149 | 53.7% | 46.3% | +0.0511 | -0.0271 |
| fkl | 1 | pool_trained | rkl | quad=LH | 190 | +0.0069 | 81.6% | 17.9% | +0.0116 | -0.0144 |
| fkl | 1 | pool_trained | fkl | quad=LH | 190 | +0.1096 | 83.7% | 16.3% | +0.1366 | -0.0291 |
| fkl | 1 | pool_trained | rkl | quad=LL | 190 | +0.0196 | 58.9% | 40.0% | +0.0703 | -0.0546 |
| fkl | 1 | pool_trained | fkl | quad=LL | 190 | +0.0378 | 61.6% | 37.4% | +0.0731 | -0.0193 |
| fkl | 1 | pool_trained | rkl | top1match=True | 418 | +0.0049 | 63.4% | 36.1% | +0.0327 | -0.0437 |
| fkl | 1 | pool_trained | fkl | top1match=True | 418 | +0.0372 | 69.1% | 30.4% | +0.0627 | -0.0203 |
| fkl | 1 | pool_trained | rkl | top1match=False | 342 | +0.0248 | 61.4% | 38.3% | +0.0598 | -0.0311 |
| fkl | 1 | pool_trained | fkl | top1match=False | 342 | +0.0528 | 64.0% | 36.0% | +0.0976 | -0.0268 |
| fkl | 2 | pool_trained | rkl | quad=HH | 190 | +0.0097 | 61.6% | 38.4% | +0.0316 | -0.0253 |
| fkl | 2 | pool_trained | fkl | quad=HH | 190 | +0.0276 | 73.2% | 26.8% | +0.0427 | -0.0137 |
| fkl | 2 | pool_trained | rkl | quad=HL | 190 | +0.0360 | 53.2% | 46.8% | +0.1081 | -0.0458 |
| fkl | 2 | pool_trained | fkl | quad=HL | 190 | +0.0280 | 60.5% | 39.5% | +0.0658 | -0.0300 |
| fkl | 2 | pool_trained | rkl | quad=LH | 190 | +0.0101 | 83.2% | 16.8% | +0.0160 | -0.0190 |
| fkl | 2 | pool_trained | fkl | quad=LH | 190 | +0.2011 | 90.5% | 9.5% | +0.2247 | -0.0239 |
| fkl | 2 | pool_trained | rkl | quad=LL | 190 | +0.0338 | 54.2% | 45.8% | +0.0997 | -0.0443 |
| fkl | 2 | pool_trained | fkl | quad=LL | 190 | +0.0549 | 56.3% | 43.7% | +0.1143 | -0.0218 |
| fkl | 2 | pool_trained | rkl | top1match=True | 418 | +0.0079 | 62.0% | 38.0% | +0.0366 | -0.0389 |
| fkl | 2 | pool_trained | fkl | top1match=True | 418 | +0.0656 | 69.6% | 30.4% | +0.1017 | -0.0171 |
| fkl | 2 | pool_trained | rkl | top1match=False | 342 | +0.0401 | 64.3% | 35.7% | +0.0815 | -0.0345 |
| fkl | 2 | pool_trained | fkl | top1match=False | 342 | +0.0929 | 70.8% | 29.2% | +0.1438 | -0.0302 |
| fkl | 5 | pool_trained | rkl | quad=HH | 190 | +0.0241 | 64.7% | 35.3% | +0.0561 | -0.0348 |
| fkl | 5 | pool_trained | fkl | quad=HH | 190 | +0.0648 | 84.7% | 15.3% | +0.0799 | -0.0189 |
| fkl | 5 | pool_trained | rkl | quad=HL | 190 | +0.0904 | 64.7% | 35.3% | +0.1819 | -0.0775 |
| fkl | 5 | pool_trained | fkl | quad=HL | 190 | +0.0720 | 71.6% | 28.4% | +0.1159 | -0.0388 |
| fkl | 5 | pool_trained | rkl | quad=LH | 190 | +0.0305 | 93.2% | 6.8% | +0.0339 | -0.0156 |
| fkl | 5 | pool_trained | fkl | quad=LH | 190 | +0.5038 | 99.5% | 0.5% | +0.5066 | -0.0160 |
| fkl | 5 | pool_trained | rkl | quad=LL | 190 | +0.0638 | 61.6% | 38.4% | +0.1680 | -0.1031 |
| fkl | 5 | pool_trained | fkl | quad=LL | 190 | +0.1353 | 64.2% | 35.3% | +0.2256 | -0.0272 |
| fkl | 5 | pool_trained | rkl | top1match=True | 418 | +0.0156 | 66.5% | 33.5% | +0.0609 | -0.0742 |
| fkl | 5 | pool_trained | fkl | top1match=True | 418 | +0.1570 | 77.0% | 23.0% | +0.2111 | -0.0246 |
| fkl | 5 | pool_trained | rkl | top1match=False | 342 | +0.0969 | 76.6% | 23.4% | +0.1451 | -0.0609 |
| fkl | 5 | pool_trained | fkl | top1match=False | 342 | +0.2392 | 83.6% | 16.1% | +0.2934 | -0.0384 |

### pool_other

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_other | rkl | quad=HH | 4290 | +0.0101 | 57.3% | 42.7% | +0.0410 | -0.0313 |
| rkl | 1 | pool_other | fkl | quad=HH | 4290 | +0.0069 | 56.8% | 43.1% | +0.0344 | -0.0293 |
| rkl | 1 | pool_other | rkl | quad=HL | 2060 | +0.0206 | 58.0% | 41.9% | +0.0843 | -0.0676 |
| rkl | 1 | pool_other | fkl | quad=HL | 2060 | +0.0081 | 56.6% | 43.3% | +0.0440 | -0.0388 |
| rkl | 1 | pool_other | rkl | quad=LH | 2699 | +0.0034 | 55.8% | 43.7% | +0.0207 | -0.0186 |
| rkl | 1 | pool_other | fkl | quad=LH | 2699 | +0.0169 | 57.4% | 42.6% | +0.0683 | -0.0523 |
| rkl | 1 | pool_other | rkl | quad=LL | 9212 | +0.0091 | 54.5% | 42.7% | +0.0623 | -0.0580 |
| rkl | 1 | pool_other | fkl | quad=LL | 9212 | +0.0087 | 54.1% | 42.8% | +0.0561 | -0.0505 |
| rkl | 1 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0000 | 54.0% | 45.6% | +0.0010 | -0.0012 |
| rkl | 1 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0000 | 48.6% | 50.4% | +0.0012 | -0.0011 |
| rkl | 1 | pool_other | rkl | top1match=True | 76139 | +0.0008 | 54.2% | 45.3% | +0.0068 | -0.0063 |
| rkl | 1 | pool_other | fkl | top1match=True | 76139 | +0.0004 | 49.3% | 49.7% | +0.0042 | -0.0034 |
| rkl | 1 | pool_other | rkl | top1match=False | 9904 | +0.0116 | 55.3% | 43.0% | +0.0547 | -0.0433 |
| rkl | 1 | pool_other | fkl | top1match=False | 9904 | +0.0143 | 55.8% | 42.6% | +0.0723 | -0.0610 |
| rkl | 2 | pool_other | rkl | quad=HH | 4290 | +0.0185 | 63.9% | 36.1% | +0.0474 | -0.0326 |
| rkl | 2 | pool_other | fkl | quad=HH | 4290 | +0.0115 | 60.5% | 39.5% | +0.0395 | -0.0315 |
| rkl | 2 | pool_other | rkl | quad=HL | 2060 | +0.0338 | 64.1% | 35.9% | +0.0953 | -0.0760 |
| rkl | 2 | pool_other | fkl | quad=HL | 2060 | +0.0139 | 62.4% | 37.6% | +0.0493 | -0.0448 |
| rkl | 2 | pool_other | rkl | quad=LH | 2699 | +0.0071 | 59.9% | 39.7% | +0.0240 | -0.0184 |
| rkl | 2 | pool_other | fkl | quad=LH | 2699 | +0.0266 | 59.7% | 40.2% | +0.0806 | -0.0534 |
| rkl | 2 | pool_other | rkl | quad=LL | 9212 | +0.0200 | 58.8% | 38.5% | +0.0729 | -0.0596 |
| rkl | 2 | pool_other | fkl | quad=LL | 9212 | +0.0130 | 57.5% | 39.6% | +0.0618 | -0.0569 |
| rkl | 2 | pool_other | rkl | quad=floor<0.2 | 67782 | +0.0002 | 58.2% | 41.5% | +0.0011 | -0.0012 |
| rkl | 2 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0000 | 47.4% | 51.7% | +0.0013 | -0.0011 |
| rkl | 2 | pool_other | rkl | top1match=True | 76139 | +0.0020 | 58.6% | 41.0% | +0.0079 | -0.0063 |
| rkl | 2 | pool_other | fkl | top1match=True | 76139 | +0.0007 | 48.7% | 50.4% | +0.0048 | -0.0033 |
| rkl | 2 | pool_other | rkl | top1match=False | 9904 | +0.0209 | 60.1% | 38.4% | +0.0644 | -0.0464 |
| rkl | 2 | pool_other | fkl | top1match=False | 9904 | +0.0223 | 59.4% | 39.2% | +0.0825 | -0.0680 |
| rkl | 5 | pool_other | rkl | quad=HH | 4290 | +0.0511 | 72.8% | 27.2% | +0.0846 | -0.0387 |
| rkl | 5 | pool_other | fkl | quad=HH | 4290 | +0.0292 | 65.2% | 34.8% | +0.0662 | -0.0398 |
| rkl | 5 | pool_other | rkl | quad=HL | 2060 | +0.0929 | 74.6% | 25.4% | +0.1557 | -0.0916 |
| rkl | 5 | pool_other | fkl | quad=HL | 2060 | +0.0381 | 70.9% | 29.1% | +0.0785 | -0.0602 |
| rkl | 5 | pool_other | rkl | quad=LH | 2699 | +0.0174 | 64.7% | 35.1% | +0.0397 | -0.0236 |
| rkl | 5 | pool_other | fkl | quad=LH | 2699 | +0.0627 | 61.1% | 38.9% | +0.1463 | -0.0685 |
| rkl | 5 | pool_other | rkl | quad=LL | 9212 | +0.0541 | 66.0% | 32.5% | +0.1146 | -0.0665 |
| rkl | 5 | pool_other | fkl | quad=LL | 9212 | +0.0237 | 62.4% | 36.0% | +0.0845 | -0.0805 |
| rkl | 5 | pool_other | rkl | quad=floor<0.2 | 67782 | +0.0006 | 70.1% | 29.7% | +0.0015 | -0.0016 |
| rkl | 5 | pool_other | fkl | quad=floor<0.2 | 67782 | -0.0000 | 40.3% | 59.4% | +0.0019 | -0.0013 |
| rkl | 5 | pool_other | rkl | top1match=True | 76139 | +0.0061 | 70.3% | 29.5% | +0.0117 | -0.0073 |
| rkl | 5 | pool_other | fkl | top1match=True | 76139 | +0.0014 | 43.0% | 56.6% | +0.0082 | -0.0037 |
| rkl | 5 | pool_other | rkl | top1match=False | 9904 | +0.0538 | 65.5% | 33.6% | +0.1105 | -0.0550 |
| rkl | 5 | pool_other | fkl | top1match=False | 9904 | +0.0487 | 62.5% | 36.6% | +0.1309 | -0.0903 |
| fkl | 1 | pool_other | rkl | quad=HH | 4290 | +0.0123 | 58.8% | 41.2% | +0.0433 | -0.0319 |
| fkl | 1 | pool_other | fkl | quad=HH | 4290 | +0.0254 | 71.9% | 28.1% | +0.0449 | -0.0244 |
| fkl | 1 | pool_other | rkl | quad=HL | 2060 | +0.0143 | 52.4% | 47.6% | +0.0907 | -0.0697 |
| fkl | 1 | pool_other | fkl | quad=HL | 2060 | +0.0166 | 55.8% | 44.2% | +0.0586 | -0.0364 |
| fkl | 1 | pool_other | rkl | quad=LH | 2699 | +0.0099 | 70.7% | 29.2% | +0.0223 | -0.0199 |
| fkl | 1 | pool_other | fkl | quad=LH | 2699 | +0.0883 | 82.1% | 17.9% | +0.1165 | -0.0408 |
| fkl | 1 | pool_other | rkl | quad=LL | 9212 | +0.0053 | 52.9% | 45.1% | +0.0657 | -0.0654 |
| fkl | 1 | pool_other | fkl | quad=LL | 9212 | +0.0349 | 58.9% | 38.9% | +0.0848 | -0.0386 |
| fkl | 1 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0005 | 33.3% | 66.5% | +0.0012 | -0.0013 |
| fkl | 1 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0006 | 65.5% | 34.0% | +0.0016 | -0.0013 |
| fkl | 1 | pool_other | rkl | top1match=True | 76139 | -0.0009 | 35.1% | 64.6% | +0.0086 | -0.0061 |
| fkl | 1 | pool_other | fkl | top1match=True | 76139 | +0.0023 | 64.9% | 34.6% | +0.0056 | -0.0038 |
| fkl | 1 | pool_other | rkl | top1match=False | 9904 | +0.0195 | 62.7% | 36.1% | +0.0592 | -0.0488 |
| fkl | 1 | pool_other | fkl | top1match=False | 9904 | +0.0573 | 69.5% | 29.3% | +0.1042 | -0.0517 |
| fkl | 2 | pool_other | rkl | quad=HH | 4290 | +0.0240 | 64.9% | 35.1% | +0.0544 | -0.0322 |
| fkl | 2 | pool_other | fkl | quad=HH | 4290 | +0.0480 | 80.9% | 19.1% | +0.0651 | -0.0245 |
| fkl | 2 | pool_other | rkl | quad=HL | 2060 | +0.0225 | 52.9% | 47.1% | +0.1069 | -0.0723 |
| fkl | 2 | pool_other | fkl | quad=HL | 2060 | +0.0288 | 57.9% | 42.1% | +0.0731 | -0.0320 |
| fkl | 2 | pool_other | rkl | quad=LH | 2699 | +0.0197 | 76.6% | 23.3% | +0.0323 | -0.0219 |
| fkl | 2 | pool_other | fkl | quad=LH | 2699 | +0.1684 | 91.6% | 8.4% | +0.1871 | -0.0348 |
| fkl | 2 | pool_other | rkl | quad=LL | 9212 | +0.0094 | 54.5% | 44.5% | +0.0734 | -0.0687 |
| fkl | 2 | pool_other | fkl | quad=LL | 9212 | +0.0641 | 62.7% | 36.1% | +0.1213 | -0.0328 |
| fkl | 2 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0008 | 28.7% | 71.3% | +0.0014 | -0.0016 |
| fkl | 2 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0012 | 66.6% | 33.2% | +0.0025 | -0.0013 |
| fkl | 2 | pool_other | rkl | top1match=True | 76139 | -0.0013 | 30.9% | 69.0% | +0.0104 | -0.0065 |
| fkl | 2 | pool_other | fkl | top1match=True | 76139 | +0.0044 | 66.1% | 33.6% | +0.0085 | -0.0036 |
| fkl | 2 | pool_other | rkl | top1match=False | 9904 | +0.0337 | 69.6% | 29.7% | +0.0703 | -0.0513 |
| fkl | 2 | pool_other | fkl | top1match=False | 9904 | +0.1068 | 77.8% | 21.6% | +0.1506 | -0.0478 |
| fkl | 5 | pool_other | rkl | quad=HH | 4290 | +0.0607 | 70.5% | 29.5% | +0.1053 | -0.0457 |
| fkl | 5 | pool_other | fkl | quad=HH | 4290 | +0.1176 | 87.7% | 12.3% | +0.1382 | -0.0288 |
| fkl | 5 | pool_other | rkl | quad=HL | 2060 | +0.0568 | 55.3% | 44.7% | +0.1839 | -0.1004 |
| fkl | 5 | pool_other | fkl | quad=HL | 2060 | +0.0697 | 62.7% | 37.3% | +0.1354 | -0.0410 |
| fkl | 5 | pool_other | rkl | quad=LH | 2699 | +0.0478 | 82.7% | 17.2% | +0.0652 | -0.0354 |
| fkl | 5 | pool_other | fkl | quad=LH | 2699 | +0.4050 | 98.1% | 1.9% | +0.4137 | -0.0364 |
| fkl | 5 | pool_other | rkl | quad=LL | 9212 | +0.0229 | 57.0% | 42.7% | +0.1150 | -0.0997 |
| fkl | 5 | pool_other | fkl | quad=LL | 9212 | +0.1531 | 66.5% | 33.1% | +0.2475 | -0.0346 |
| fkl | 5 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0019 | 24.1% | 75.9% | +0.0021 | -0.0031 |
| fkl | 5 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0029 | 62.4% | 37.5% | +0.0057 | -0.0018 |
| fkl | 5 | pool_other | rkl | top1match=True | 76139 | -0.0032 | 26.7% | 73.3% | +0.0165 | -0.0104 |
| fkl | 5 | pool_other | fkl | top1match=True | 76139 | +0.0104 | 62.6% | 37.3% | +0.0194 | -0.0046 |
| fkl | 5 | pool_other | rkl | top1match=False | 9904 | +0.0843 | 77.1% | 22.8% | +0.1277 | -0.0623 |
| fkl | 5 | pool_other | fkl | top1match=False | 9904 | +0.2577 | 85.5% | 14.3% | +0.3093 | -0.0477 |

### heldout_student

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0009 | 53.2% | 46.3% | +0.0068 | -0.0059 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0003 | 47.7% | 51.5% | +0.0033 | -0.0025 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0039 | 53.4% | 45.2% | +0.0273 | -0.0236 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0027 | 51.9% | 46.9% | +0.0285 | -0.0257 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0024 | 52.3% | 46.2% | +0.0252 | -0.0234 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0017 | 51.6% | 47.3% | +0.0369 | -0.0367 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0044 | 54.5% | 45.1% | +0.0282 | -0.0243 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0044 | 52.8% | 47.0% | +0.0398 | -0.0354 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0056 | 54.7% | 45.0% | +0.0312 | -0.0253 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0065 | 54.1% | 45.8% | +0.0426 | -0.0361 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0051 | 54.2% | 45.7% | +0.0293 | -0.0236 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0073 | 53.9% | 46.1% | +0.0421 | -0.0334 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0063 | 55.2% | 44.8% | +0.0321 | -0.0255 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0094 | 57.3% | 42.7% | +0.0385 | -0.0296 |
| rkl | 1 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0114 | 56.3% | 43.7% | +0.0462 | -0.0335 |
| rkl | 1 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0069 | 57.6% | 42.4% | +0.0316 | -0.0265 |
| rkl | 1 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0112 | 55.0% | 44.9% | +0.0593 | -0.0478 |
| rkl | 1 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0044 | 54.0% | 45.8% | +0.0355 | -0.0322 |
| rkl | 1 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0076 | 54.1% | 45.3% | +0.0617 | -0.0570 |
| rkl | 1 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0032 | 53.2% | 46.1% | +0.0370 | -0.0357 |
| rkl | 1 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0059 | 53.3% | 46.1% | +0.0462 | -0.0406 |
| rkl | 1 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0027 | 52.6% | 46.5% | +0.0343 | -0.0330 |
| rkl | 1 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0002 | 53.1% | 46.3% | +0.0020 | -0.0018 |
| rkl | 1 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0008 | 47.9% | 51.2% | +0.0066 | -0.0047 |
| rkl | 1 | heldout_student | rkl | top1match=True | 107227 | +0.0006 | 53.3% | 46.3% | +0.0066 | -0.0063 |
| rkl | 1 | heldout_student | fkl | top1match=True | 107227 | +0.0002 | 48.3% | 51.0% | +0.0044 | -0.0038 |
| rkl | 1 | heldout_student | rkl | top1match=False | 14932 | +0.0097 | 53.9% | 44.9% | +0.0532 | -0.0423 |
| rkl | 1 | heldout_student | fkl | top1match=False | 14932 | +0.0092 | 54.2% | 44.7% | +0.0664 | -0.0599 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0020 | 57.2% | 42.4% | +0.0076 | -0.0056 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0006 | 46.4% | 52.9% | +0.0041 | -0.0024 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0063 | 56.4% | 42.5% | +0.0297 | -0.0246 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0034 | 53.8% | 45.3% | +0.0300 | -0.0280 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0075 | 56.0% | 42.8% | +0.0301 | -0.0218 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0048 | 53.4% | 45.5% | +0.0410 | -0.0376 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0087 | 58.0% | 41.5% | +0.0330 | -0.0251 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0092 | 55.0% | 44.7% | +0.0457 | -0.0357 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0117 | 59.0% | 40.7% | +0.0364 | -0.0240 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0123 | 56.6% | 43.4% | +0.0498 | -0.0367 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0125 | 60.8% | 39.2% | +0.0360 | -0.0239 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0163 | 58.6% | 41.4% | +0.0524 | -0.0349 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0144 | 59.7% | 40.3% | +0.0425 | -0.0271 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0226 | 63.0% | 37.0% | +0.0530 | -0.0292 |
| rkl | 2 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0238 | 64.3% | 35.7% | +0.0565 | -0.0353 |
| rkl | 2 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0128 | 62.1% | 37.9% | +0.0381 | -0.0287 |
| rkl | 2 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0213 | 61.4% | 38.5% | +0.0655 | -0.0491 |
| rkl | 2 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0106 | 59.3% | 40.5% | +0.0405 | -0.0332 |
| rkl | 2 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0204 | 59.5% | 39.9% | +0.0687 | -0.0515 |
| rkl | 2 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0080 | 57.0% | 42.3% | +0.0402 | -0.0354 |
| rkl | 2 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0119 | 58.2% | 41.2% | +0.0521 | -0.0447 |
| rkl | 2 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0056 | 55.1% | 44.2% | +0.0393 | -0.0361 |
| rkl | 2 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0005 | 56.8% | 42.7% | +0.0022 | -0.0018 |
| rkl | 2 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0014 | 46.6% | 52.6% | +0.0083 | -0.0046 |
| rkl | 2 | heldout_student | rkl | top1match=True | 107227 | +0.0017 | 57.2% | 42.4% | +0.0075 | -0.0060 |
| rkl | 2 | heldout_student | fkl | top1match=True | 107227 | +0.0005 | 47.4% | 52.0% | +0.0050 | -0.0037 |
| rkl | 2 | heldout_student | rkl | top1match=False | 14932 | +0.0194 | 58.7% | 40.2% | +0.0617 | -0.0419 |
| rkl | 2 | heldout_student | fkl | top1match=False | 14932 | +0.0189 | 58.3% | 40.7% | +0.0771 | -0.0638 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0051 | 68.1% | 31.7% | +0.0109 | -0.0073 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0017 | 40.3% | 59.3% | +0.0076 | -0.0024 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0184 | 61.9% | 37.4% | +0.0448 | -0.0249 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0087 | 54.7% | 44.8% | +0.0445 | -0.0350 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0177 | 60.3% | 39.0% | +0.0458 | -0.0255 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0082 | 54.1% | 45.3% | +0.0585 | -0.0518 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0225 | 62.8% | 37.0% | +0.0527 | -0.0287 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0188 | 56.6% | 43.4% | +0.0701 | -0.0481 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0280 | 65.4% | 34.4% | +0.0583 | -0.0292 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0275 | 58.1% | 41.9% | +0.0808 | -0.0465 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0333 | 67.9% | 32.1% | +0.0623 | -0.0280 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0378 | 62.2% | 37.8% | +0.0888 | -0.0463 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0440 | 76.1% | 23.9% | +0.0697 | -0.0377 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0526 | 70.3% | 29.7% | +0.0921 | -0.0410 |
| rkl | 5 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0629 | 76.1% | 23.9% | +0.0970 | -0.0453 |
| rkl | 5 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0346 | 68.8% | 31.2% | +0.0674 | -0.0379 |
| rkl | 5 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0569 | 70.3% | 29.7% | +0.1060 | -0.0595 |
| rkl | 5 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0259 | 63.4% | 36.6% | +0.0645 | -0.0410 |
| rkl | 5 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0462 | 67.3% | 32.4% | +0.1019 | -0.0688 |
| rkl | 5 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0187 | 61.9% | 37.9% | +0.0591 | -0.0472 |
| rkl | 5 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0337 | 66.5% | 33.3% | +0.0753 | -0.0494 |
| rkl | 5 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0154 | 59.7% | 39.9% | +0.0557 | -0.0448 |
| rkl | 5 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0014 | 66.6% | 33.1% | +0.0033 | -0.0024 |
| rkl | 5 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0028 | 40.5% | 59.2% | +0.0154 | -0.0057 |
| rkl | 5 | heldout_student | rkl | top1match=True | 107227 | +0.0050 | 67.2% | 32.6% | +0.0109 | -0.0071 |
| rkl | 5 | heldout_student | fkl | top1match=True | 107227 | +0.0012 | 42.3% | 57.5% | +0.0085 | -0.0042 |
| rkl | 5 | heldout_student | rkl | top1match=False | 14932 | +0.0452 | 64.8% | 34.5% | +0.0975 | -0.0522 |
| rkl | 5 | heldout_student | fkl | top1match=False | 14932 | +0.0423 | 62.0% | 37.4% | +0.1201 | -0.0860 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | -0.0001 | 35.1% | 64.7% | +0.0091 | -0.0051 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0009 | 66.2% | 33.3% | +0.0031 | -0.0034 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0013 | 55.4% | 43.9% | +0.0246 | -0.0282 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0146 | 64.9% | 34.3% | +0.0359 | -0.0253 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0043 | 57.1% | 42.1% | +0.0259 | -0.0250 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0257 | 65.3% | 33.9% | +0.0541 | -0.0283 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0049 | 56.5% | 43.3% | +0.0289 | -0.0263 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0297 | 68.0% | 32.0% | +0.0571 | -0.0284 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0082 | 58.9% | 41.0% | +0.0323 | -0.0265 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0368 | 71.3% | 28.7% | +0.0629 | -0.0279 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0096 | 62.2% | 37.8% | +0.0307 | -0.0250 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0440 | 76.2% | 23.8% | +0.0656 | -0.0246 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0152 | 64.2% | 35.8% | +0.0359 | -0.0221 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0445 | 80.3% | 19.7% | +0.0600 | -0.0185 |
| fkl | 1 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0108 | 57.8% | 42.2% | +0.0458 | -0.0372 |
| fkl | 1 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0149 | 65.3% | 34.7% | +0.0375 | -0.0276 |
| fkl | 1 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0108 | 54.1% | 45.9% | +0.0595 | -0.0468 |
| fkl | 1 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0174 | 64.4% | 35.6% | +0.0435 | -0.0296 |
| fkl | 1 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0085 | 51.6% | 48.1% | +0.0656 | -0.0526 |
| fkl | 1 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0165 | 60.0% | 39.6% | +0.0476 | -0.0304 |
| fkl | 1 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0026 | 50.0% | 49.6% | +0.0482 | -0.0433 |
| fkl | 1 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0178 | 59.1% | 40.1% | +0.0477 | -0.0259 |
| fkl | 1 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | -0.0000 | 38.4% | 61.3% | +0.0028 | -0.0018 |
| fkl | 1 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0061 | 68.4% | 31.2% | +0.0104 | -0.0033 |
| fkl | 1 | heldout_student | rkl | top1match=True | 107227 | -0.0009 | 38.1% | 61.6% | +0.0074 | -0.0061 |
| fkl | 1 | heldout_student | fkl | top1match=True | 107227 | +0.0025 | 66.6% | 33.0% | +0.0058 | -0.0040 |
| fkl | 1 | heldout_student | rkl | top1match=False | 14932 | +0.0177 | 61.8% | 37.4% | +0.0545 | -0.0428 |
| fkl | 1 | heldout_student | fkl | top1match=False | 14932 | +0.0493 | 69.2% | 30.0% | +0.0925 | -0.0491 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0000 | 30.4% | 69.4% | +0.0119 | -0.0052 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0019 | 66.7% | 33.1% | +0.0044 | -0.0032 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0039 | 57.6% | 42.0% | +0.0288 | -0.0302 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0289 | 69.7% | 29.9% | +0.0515 | -0.0233 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0082 | 60.2% | 39.3% | +0.0308 | -0.0264 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0492 | 72.2% | 27.6% | +0.0777 | -0.0249 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0088 | 61.4% | 38.6% | +0.0338 | -0.0309 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0567 | 77.2% | 22.8% | +0.0818 | -0.0280 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0149 | 64.7% | 35.2% | +0.0388 | -0.0289 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0731 | 81.4% | 18.6% | +0.0956 | -0.0255 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0222 | 70.8% | 29.2% | +0.0418 | -0.0253 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0869 | 86.8% | 13.2% | +0.1036 | -0.0224 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0320 | 76.4% | 23.6% | +0.0475 | -0.0181 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0843 | 92.1% | 7.9% | +0.0929 | -0.0165 |
| fkl | 2 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0256 | 64.7% | 35.3% | +0.0601 | -0.0376 |
| fkl | 2 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0327 | 76.3% | 23.7% | +0.0515 | -0.0280 |
| fkl | 2 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0242 | 58.8% | 41.1% | +0.0738 | -0.0468 |
| fkl | 2 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0357 | 71.2% | 28.7% | +0.0616 | -0.0285 |
| fkl | 2 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0158 | 53.2% | 46.5% | +0.0768 | -0.0539 |
| fkl | 2 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0324 | 65.2% | 34.4% | +0.0652 | -0.0295 |
| fkl | 2 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0077 | 50.3% | 49.4% | +0.0594 | -0.0447 |
| fkl | 2 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0352 | 63.4% | 36.3% | +0.0690 | -0.0235 |
| fkl | 2 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0000 | 35.1% | 64.8% | +0.0038 | -0.0021 |
| fkl | 2 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0117 | 70.0% | 29.8% | +0.0176 | -0.0021 |
| fkl | 2 | heldout_student | rkl | top1match=True | 107227 | -0.0011 | 34.6% | 65.3% | +0.0091 | -0.0065 |
| fkl | 2 | heldout_student | fkl | top1match=True | 107227 | +0.0049 | 68.1% | 31.7% | +0.0090 | -0.0038 |
| fkl | 2 | heldout_student | rkl | top1match=False | 14932 | +0.0320 | 68.9% | 30.7% | +0.0664 | -0.0447 |
| fkl | 2 | heldout_student | fkl | top1match=False | 14932 | +0.0968 | 77.9% | 21.7% | +0.1367 | -0.0448 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0000 | 25.8% | 74.1% | +0.0214 | -0.0075 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0044 | 62.1% | 37.8% | +0.0092 | -0.0035 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0098 | 59.1% | 40.8% | +0.0471 | -0.0441 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0686 | 73.6% | 26.3% | +0.1035 | -0.0287 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0177 | 64.3% | 35.6% | +0.0494 | -0.0393 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.1188 | 78.3% | 21.7% | +0.1586 | -0.0251 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0265 | 65.4% | 34.6% | +0.0614 | -0.0393 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.1395 | 83.5% | 16.5% | +0.1723 | -0.0268 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0362 | 68.8% | 31.2% | +0.0704 | -0.0392 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.1775 | 88.4% | 11.6% | +0.2044 | -0.0263 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0590 | 79.4% | 20.6% | +0.0825 | -0.0318 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.2125 | 94.5% | 5.5% | +0.2266 | -0.0273 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0885 | 89.1% | 10.9% | +0.1036 | -0.0348 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.2124 | 97.9% | 2.1% | +0.2175 | -0.0229 |
| fkl | 5 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0716 | 74.4% | 25.6% | +0.1131 | -0.0495 |
| fkl | 5 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0828 | 84.9% | 15.1% | +0.1047 | -0.0409 |
| fkl | 5 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0539 | 64.8% | 35.2% | +0.1184 | -0.0650 |
| fkl | 5 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0862 | 78.1% | 21.9% | +0.1207 | -0.0366 |
| fkl | 5 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0375 | 55.8% | 44.1% | +0.1212 | -0.0683 |
| fkl | 5 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0775 | 69.7% | 30.2% | +0.1260 | -0.0342 |
| fkl | 5 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0239 | 51.8% | 48.2% | +0.1050 | -0.0634 |
| fkl | 5 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0871 | 67.1% | 32.8% | +0.1421 | -0.0250 |
| fkl | 5 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | -0.0000 | 31.5% | 68.5% | +0.0082 | -0.0038 |
| fkl | 5 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0282 | 66.5% | 33.4% | +0.0433 | -0.0017 |
| fkl | 5 | heldout_student | rkl | top1match=True | 107227 | -0.0023 | 30.9% | 69.1% | +0.0144 | -0.0097 |
| fkl | 5 | heldout_student | fkl | top1match=True | 107227 | +0.0119 | 64.9% | 35.0% | +0.0207 | -0.0045 |
| fkl | 5 | heldout_student | rkl | top1match=False | 14932 | +0.0775 | 77.1% | 22.7% | +0.1173 | -0.0572 |
| fkl | 5 | heldout_student | fkl | top1match=False | 14932 | +0.2344 | 85.9% | 14.0% | +0.2805 | -0.0472 |

### heldout_teacher

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0018 | 57.4% | 42.5% | +0.0163 | -0.0177 |
| rkl | 1 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0003 | 51.0% | 48.1% | +0.0101 | -0.0100 |
| rkl | 1 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0017 | 58.4% | 41.5% | +0.0160 | -0.0184 |
| rkl | 1 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0002 | 50.1% | 48.9% | +0.0103 | -0.0103 |
| rkl | 1 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0020 | 56.5% | 43.2% | +0.0166 | -0.0171 |
| rkl | 1 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0004 | 49.5% | 49.0% | +0.0109 | -0.0101 |
| rkl | 1 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0013 | 58.9% | 40.9% | +0.0107 | -0.0123 |
| rkl | 1 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0002 | 49.9% | 48.8% | +0.0039 | -0.0036 |
| rkl | 1 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0036 | 54.9% | 44.8% | +0.0337 | -0.0332 |
| rkl | 1 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0008 | 52.5% | 46.7% | +0.0232 | -0.0244 |
| rkl | 1 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0031 | 54.3% | 45.4% | +0.0310 | -0.0302 |
| rkl | 1 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0001 | 51.6% | 47.6% | +0.0270 | -0.0290 |
| rkl | 1 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0033 | 54.3% | 45.7% | +0.0329 | -0.0319 |
| rkl | 1 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0004 | 51.3% | 48.7% | +0.0280 | -0.0287 |
| rkl | 1 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0037 | 53.6% | 46.4% | +0.0329 | -0.0301 |
| rkl | 1 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0005 | 50.8% | 49.1% | +0.0292 | -0.0292 |
| rkl | 1 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0029 | 53.2% | 46.8% | +0.0295 | -0.0273 |
| rkl | 1 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0003 | 50.1% | 49.9% | +0.0281 | -0.0277 |
| rkl | 1 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0006 | 49.7% | 50.3% | +0.0253 | -0.0238 |
| rkl | 1 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0066 | 44.3% | 55.7% | +0.0227 | -0.0299 |
| rkl | 2 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0037 | 62.8% | 37.1% | +0.0171 | -0.0190 |
| rkl | 2 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0007 | 52.2% | 47.0% | +0.0106 | -0.0103 |
| rkl | 2 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0038 | 65.0% | 34.9% | +0.0167 | -0.0202 |
| rkl | 2 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0005 | 51.7% | 47.6% | +0.0108 | -0.0106 |
| rkl | 2 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0039 | 62.7% | 37.1% | +0.0171 | -0.0186 |
| rkl | 2 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0008 | 50.1% | 48.6% | +0.0115 | -0.0103 |
| rkl | 2 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0025 | 65.8% | 34.0% | +0.0110 | -0.0138 |
| rkl | 2 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0004 | 50.9% | 48.0% | +0.0042 | -0.0036 |
| rkl | 2 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0072 | 58.8% | 40.9% | +0.0360 | -0.0342 |
| rkl | 2 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0016 | 54.8% | 44.5% | +0.0240 | -0.0259 |
| rkl | 2 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0061 | 58.0% | 41.7% | +0.0328 | -0.0312 |
| rkl | 2 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0003 | 53.7% | 45.6% | +0.0271 | -0.0312 |
| rkl | 2 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0074 | 57.8% | 42.2% | +0.0359 | -0.0318 |
| rkl | 2 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0014 | 52.7% | 47.2% | +0.0293 | -0.0298 |
| rkl | 2 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0077 | 57.2% | 42.8% | +0.0360 | -0.0302 |
| rkl | 2 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0014 | 51.7% | 48.3% | +0.0308 | -0.0301 |
| rkl | 2 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0073 | 57.0% | 43.0% | +0.0333 | -0.0271 |
| rkl | 2 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0016 | 51.3% | 48.7% | +0.0304 | -0.0286 |
| rkl | 2 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0035 | 57.0% | 43.0% | +0.0252 | -0.0254 |
| rkl | 2 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0027 | 49.3% | 50.7% | +0.0263 | -0.0309 |
| rkl | 5 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0091 | 73.1% | 26.8% | +0.0216 | -0.0248 |
| rkl | 5 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0014 | 55.3% | 44.3% | +0.0131 | -0.0132 |
| rkl | 5 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0093 | 74.3% | 25.6% | +0.0215 | -0.0260 |
| rkl | 5 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0014 | 55.0% | 44.7% | +0.0134 | -0.0133 |
| rkl | 5 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0097 | 73.9% | 26.0% | +0.0221 | -0.0252 |
| rkl | 5 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0016 | 51.3% | 48.1% | +0.0151 | -0.0129 |
| rkl | 5 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0060 | 77.3% | 22.6% | +0.0134 | -0.0194 |
| rkl | 5 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0010 | 54.0% | 45.5% | +0.0053 | -0.0041 |
| rkl | 5 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0178 | 66.0% | 33.9% | +0.0469 | -0.0390 |
| rkl | 5 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0037 | 58.5% | 41.1% | +0.0293 | -0.0327 |
| rkl | 5 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0155 | 64.2% | 35.7% | +0.0439 | -0.0353 |
| rkl | 5 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0007 | 56.0% | 43.6% | +0.0326 | -0.0402 |
| rkl | 5 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0189 | 63.6% | 36.4% | +0.0501 | -0.0355 |
| rkl | 5 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0028 | 53.5% | 46.5% | +0.0376 | -0.0373 |
| rkl | 5 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0201 | 63.4% | 36.6% | +0.0511 | -0.0336 |
| rkl | 5 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0030 | 52.2% | 47.8% | +0.0406 | -0.0381 |
| rkl | 5 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0196 | 63.8% | 36.2% | +0.0484 | -0.0311 |
| rkl | 5 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0038 | 51.6% | 48.4% | +0.0417 | -0.0366 |
| rkl | 5 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0114 | 58.1% | 41.9% | +0.0389 | -0.0266 |
| rkl | 5 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0039 | 45.6% | 54.4% | +0.0353 | -0.0369 |
| fkl | 1 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0010 | 33.8% | 66.1% | +0.0241 | -0.0138 |
| fkl | 1 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0024 | 49.4% | 49.8% | +0.0131 | -0.0081 |
| fkl | 1 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0012 | 34.6% | 65.3% | +0.0234 | -0.0143 |
| fkl | 1 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0022 | 49.3% | 49.9% | +0.0131 | -0.0084 |
| fkl | 1 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0009 | 30.9% | 68.9% | +0.0263 | -0.0131 |
| fkl | 1 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0031 | 52.0% | 47.1% | +0.0136 | -0.0085 |
| fkl | 1 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0013 | 28.5% | 71.4% | +0.0183 | -0.0091 |
| fkl | 1 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0003 | 48.4% | 50.6% | +0.0042 | -0.0035 |
| fkl | 1 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0022 | 43.2% | 56.6% | +0.0371 | -0.0322 |
| fkl | 1 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0045 | 49.2% | 50.2% | +0.0296 | -0.0202 |
| fkl | 1 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0007 | 45.0% | 54.8% | +0.0338 | -0.0291 |
| fkl | 1 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0078 | 51.2% | 48.2% | +0.0361 | -0.0221 |
| fkl | 1 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0005 | 47.6% | 52.4% | +0.0340 | -0.0319 |
| fkl | 1 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0086 | 55.3% | 44.6% | +0.0349 | -0.0239 |
| fkl | 1 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0005 | 48.8% | 51.2% | +0.0332 | -0.0307 |
| fkl | 1 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0106 | 58.0% | 42.0% | +0.0359 | -0.0244 |
| fkl | 1 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0019 | 50.8% | 49.2% | +0.0304 | -0.0275 |
| fkl | 1 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0130 | 61.6% | 38.4% | +0.0355 | -0.0231 |
| fkl | 1 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0052 | 54.4% | 45.6% | +0.0284 | -0.0226 |
| fkl | 1 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0152 | 67.1% | 32.9% | +0.0331 | -0.0214 |
| fkl | 2 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0016 | 25.1% | 74.8% | +0.0338 | -0.0135 |
| fkl | 2 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0046 | 47.5% | 52.2% | +0.0175 | -0.0071 |
| fkl | 2 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0016 | 25.6% | 74.3% | +0.0338 | -0.0138 |
| fkl | 2 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0045 | 47.8% | 51.9% | +0.0175 | -0.0074 |
| fkl | 2 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0013 | 24.5% | 75.4% | +0.0359 | -0.0134 |
| fkl | 2 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0060 | 51.0% | 48.6% | +0.0188 | -0.0074 |
| fkl | 2 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0022 | 17.6% | 82.4% | +0.0298 | -0.0090 |
| fkl | 2 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0005 | 44.9% | 54.7% | +0.0053 | -0.0034 |
| fkl | 2 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0031 | 39.8% | 60.1% | +0.0424 | -0.0333 |
| fkl | 2 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0087 | 49.4% | 50.3% | +0.0370 | -0.0191 |
| fkl | 2 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0012 | 42.7% | 57.2% | +0.0380 | -0.0305 |
| fkl | 2 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0148 | 53.2% | 46.6% | +0.0454 | -0.0201 |
| fkl | 2 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0001 | 46.4% | 53.6% | +0.0383 | -0.0333 |
| fkl | 2 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0168 | 59.7% | 40.3% | +0.0434 | -0.0225 |
| fkl | 2 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0025 | 48.9% | 51.1% | +0.0387 | -0.0321 |
| fkl | 2 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0208 | 64.0% | 36.0% | +0.0454 | -0.0228 |
| fkl | 2 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0058 | 53.1% | 46.9% | +0.0359 | -0.0283 |
| fkl | 2 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0260 | 70.3% | 29.7% | +0.0459 | -0.0213 |
| fkl | 2 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0120 | 60.7% | 39.3% | +0.0326 | -0.0199 |
| fkl | 2 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0315 | 72.8% | 27.2% | +0.0489 | -0.0152 |
| fkl | 5 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0049 | 18.9% | 81.1% | +0.0563 | -0.0191 |
| fkl | 5 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0106 | 41.9% | 58.1% | +0.0353 | -0.0072 |
| fkl | 5 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0049 | 19.3% | 80.7% | +0.0553 | -0.0193 |
| fkl | 5 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0105 | 42.7% | 57.3% | +0.0345 | -0.0075 |
| fkl | 5 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0041 | 19.5% | 80.5% | +0.0604 | -0.0196 |
| fkl | 5 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0139 | 46.9% | 53.0% | +0.0383 | -0.0077 |
| fkl | 5 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0063 | 10.0% | 90.0% | +0.0579 | -0.0134 |
| fkl | 5 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0011 | 35.9% | 64.1% | +0.0103 | -0.0040 |
| fkl | 5 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0095 | 35.8% | 64.2% | +0.0586 | -0.0474 |
| fkl | 5 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0198 | 50.4% | 49.6% | +0.0616 | -0.0227 |
| fkl | 5 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0039 | 41.3% | 58.7% | +0.0523 | -0.0434 |
| fkl | 5 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0350 | 58.1% | 41.8% | +0.0757 | -0.0216 |
| fkl | 5 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0009 | 43.9% | 56.1% | +0.0561 | -0.0455 |
| fkl | 5 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0389 | 65.1% | 34.9% | +0.0728 | -0.0247 |
| fkl | 5 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0052 | 47.6% | 52.4% | +0.0579 | -0.0428 |
| fkl | 5 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0486 | 71.8% | 28.2% | +0.0775 | -0.0249 |
| fkl | 5 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0150 | 54.7% | 45.3% | +0.0572 | -0.0360 |
| fkl | 5 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0609 | 80.0% | 20.0% | +0.0817 | -0.0225 |
| fkl | 5 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0302 | 67.1% | 32.6% | +0.0574 | -0.0254 |
| fkl | 5 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0774 | 89.6% | 10.4% | +0.0885 | -0.0179 |
