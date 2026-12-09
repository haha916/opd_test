# 短步数选位实验 极细报告  flag=mass_hi_760

Δ = base − arm(正 = 更接近老师;负 = 该通道变差)。好/差 = Δ>0 / Δ<0 的位置比例;好均/差均 = 对应侧的条件均值。

## 四域总体

| arm | step | 域 | 通道 | n | 均值 | 中位 | P10 | P90 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_trained | rkl | 760 | +0.0251 | +0.0020 | -0.0141 | +0.0564 | 69.3% | 30.5% | +0.0442 | -0.0181 |
| rkl | 1 | pool_trained | fkl | 760 | +0.0056 | +0.0013 | -0.0701 | +0.0834 | 54.3% | 45.5% | +0.0507 | -0.0481 |
| rkl | 1 | pool_other | rkl | 86043 | +0.0024 | +0.0000 | -0.0010 | +0.0053 | 57.5% | 41.8% | +0.0126 | -0.0116 |
| rkl | 1 | pool_other | fkl | 86043 | +0.0010 | -0.0000 | -0.0034 | +0.0058 | 46.1% | 52.9% | +0.0130 | -0.0095 |
| rkl | 1 | heldout_student | rkl | 122159 | +0.0022 | +0.0000 | -0.0015 | +0.0057 | 55.8% | 43.6% | +0.0124 | -0.0108 |
| rkl | 1 | heldout_student | fkl | 122159 | +0.0007 | -0.0000 | -0.0049 | +0.0069 | 45.7% | 53.6% | +0.0131 | -0.0099 |
| rkl | 1 | heldout_teacher | rkl | 2204546 | +0.0024 | +0.0000 | -0.0096 | +0.0187 | 59.8% | 40.1% | +0.0163 | -0.0184 |
| rkl | 1 | heldout_teacher | fkl | 2204546 | +0.0001 | +0.0000 | -0.0082 | +0.0094 | 50.4% | 48.5% | +0.0103 | -0.0104 |
| rkl | 2 | pool_trained | rkl | 760 | +0.0457 | +0.0069 | -0.0053 | +0.0966 | 78.2% | 21.7% | +0.0620 | -0.0126 |
| rkl | 2 | pool_trained | fkl | 760 | +0.0115 | +0.0016 | -0.0704 | +0.1016 | 54.1% | 45.8% | +0.0658 | -0.0526 |
| rkl | 2 | pool_other | rkl | 86043 | +0.0050 | +0.0000 | -0.0005 | +0.0108 | 65.5% | 34.0% | +0.0142 | -0.0127 |
| rkl | 2 | pool_other | fkl | 86043 | +0.0008 | -0.0000 | -0.0049 | +0.0067 | 41.3% | 58.0% | +0.0161 | -0.0100 |
| rkl | 2 | heldout_student | rkl | 122159 | +0.0049 | +0.0000 | -0.0007 | +0.0106 | 63.0% | 36.6% | +0.0141 | -0.0110 |
| rkl | 2 | heldout_student | fkl | 122159 | +0.0007 | -0.0000 | -0.0064 | +0.0079 | 41.0% | 58.5% | +0.0165 | -0.0103 |
| rkl | 2 | heldout_teacher | rkl | 2204546 | +0.0051 | +0.0000 | -0.0062 | +0.0260 | 69.8% | 30.0% | +0.0167 | -0.0218 |
| rkl | 2 | heldout_teacher | fkl | 2204546 | +0.0001 | +0.0000 | -0.0085 | +0.0108 | 52.3% | 47.0% | +0.0104 | -0.0114 |
| rkl | 5 | pool_trained | rkl | 760 | +0.0989 | +0.0197 | -0.0002 | +0.2135 | 88.7% | 11.3% | +0.1133 | -0.0144 |
| rkl | 5 | pool_trained | fkl | 760 | +0.0279 | +0.0024 | -0.1355 | +0.2286 | 52.9% | 47.1% | +0.1347 | -0.0921 |
| rkl | 5 | pool_other | rkl | 86043 | +0.0124 | +0.0000 | -0.0004 | +0.0260 | 70.6% | 29.2% | +0.0242 | -0.0160 |
| rkl | 5 | pool_other | fkl | 86043 | +0.0023 | -0.0000 | -0.0088 | +0.0133 | 40.3% | 59.4% | +0.0273 | -0.0146 |
| rkl | 5 | heldout_student | rkl | 122159 | +0.0117 | +0.0000 | -0.0006 | +0.0262 | 67.4% | 32.4% | +0.0237 | -0.0134 |
| rkl | 5 | heldout_student | fkl | 122159 | +0.0027 | -0.0000 | -0.0114 | +0.0159 | 38.9% | 60.8% | +0.0294 | -0.0144 |
| rkl | 5 | heldout_teacher | rkl | 2204546 | +0.0124 | +0.0000 | -0.0035 | +0.0483 | 79.0% | 21.0% | +0.0240 | -0.0310 |
| rkl | 5 | heldout_teacher | fkl | 2204546 | +0.0001 | +0.0000 | -0.0130 | +0.0168 | 55.3% | 44.4% | +0.0136 | -0.0167 |
| fkl | 1 | pool_trained | rkl | 760 | +0.0038 | -0.0001 | -0.0335 | +0.0316 | 46.7% | 53.0% | +0.0306 | -0.0197 |
| fkl | 1 | pool_trained | fkl | 760 | +0.0771 | +0.0407 | -0.0104 | +0.2089 | 80.8% | 19.1% | +0.1016 | -0.0262 |
| fkl | 1 | pool_other | rkl | 86043 | +0.0014 | -0.0000 | -0.0030 | +0.0043 | 37.9% | 61.7% | +0.0182 | -0.0089 |
| fkl | 1 | pool_other | fkl | 86043 | +0.0085 | +0.0000 | -0.0005 | +0.0213 | 65.5% | 33.9% | +0.0173 | -0.0085 |
| fkl | 1 | heldout_student | rkl | 122159 | +0.0013 | -0.0000 | -0.0034 | +0.0048 | 40.7% | 59.0% | +0.0161 | -0.0090 |
| fkl | 1 | heldout_student | fkl | 122159 | +0.0087 | +0.0000 | -0.0006 | +0.0251 | 66.8% | 32.7% | +0.0174 | -0.0088 |
| fkl | 1 | heldout_teacher | rkl | 2204546 | -0.0008 | -0.0000 | -0.0177 | +0.0116 | 33.3% | 66.6% | +0.0248 | -0.0136 |
| fkl | 1 | heldout_teacher | fkl | 2204546 | +0.0027 | +0.0000 | -0.0062 | +0.0140 | 50.3% | 48.9% | +0.0134 | -0.0082 |
| fkl | 2 | pool_trained | rkl | 760 | +0.0089 | +0.0000 | -0.0284 | +0.0520 | 51.4% | 48.4% | +0.0382 | -0.0222 |
| fkl | 2 | pool_trained | fkl | 760 | +0.1417 | +0.0723 | +0.0000 | +0.3350 | 90.0% | 9.9% | +0.1603 | -0.0265 |
| fkl | 2 | pool_other | rkl | 86043 | +0.0029 | -0.0000 | -0.0040 | +0.0075 | 35.3% | 64.6% | +0.0246 | -0.0090 |
| fkl | 2 | pool_other | fkl | 86043 | +0.0161 | +0.0000 | -0.0004 | +0.0421 | 67.0% | 32.7% | +0.0275 | -0.0070 |
| fkl | 2 | heldout_student | rkl | 122159 | +0.0029 | -0.0000 | -0.0041 | +0.0084 | 38.8% | 61.1% | +0.0216 | -0.0090 |
| fkl | 2 | heldout_student | fkl | 122159 | +0.0166 | +0.0000 | -0.0004 | +0.0465 | 69.1% | 30.7% | +0.0273 | -0.0073 |
| fkl | 2 | heldout_teacher | rkl | 2204546 | -0.0017 | -0.0000 | -0.0231 | +0.0108 | 24.7% | 75.3% | +0.0348 | -0.0137 |
| fkl | 2 | heldout_teacher | fkl | 2204546 | +0.0052 | -0.0000 | -0.0061 | +0.0207 | 48.1% | 51.6% | +0.0185 | -0.0072 |
| fkl | 5 | pool_trained | rkl | 760 | +0.0172 | -0.0005 | -0.0557 | +0.0957 | 47.1% | 52.9% | +0.0757 | -0.0348 |
| fkl | 5 | pool_trained | fkl | 760 | +0.3451 | +0.1937 | +0.0223 | +0.8182 | 94.9% | 5.1% | +0.3651 | -0.0248 |
| fkl | 5 | pool_other | rkl | 86043 | +0.0065 | -0.0000 | -0.0112 | +0.0193 | 32.4% | 67.6% | +0.0474 | -0.0131 |
| fkl | 5 | pool_other | fkl | 86043 | +0.0386 | +0.0000 | -0.0011 | +0.0945 | 65.0% | 35.0% | +0.0634 | -0.0072 |
| fkl | 5 | heldout_student | rkl | 122159 | +0.0073 | -0.0000 | -0.0096 | +0.0217 | 36.5% | 63.4% | +0.0410 | -0.0121 |
| fkl | 5 | heldout_student | fkl | 122159 | +0.0406 | +0.0000 | -0.0008 | +0.1059 | 67.4% | 32.5% | +0.0634 | -0.0067 |
| fkl | 5 | heldout_teacher | rkl | 2204546 | -0.0048 | -0.0000 | -0.0448 | +0.0127 | 19.2% | 80.8% | +0.0589 | -0.0200 |
| fkl | 5 | heldout_teacher | fkl | 2204546 | +0.0122 | -0.0000 | -0.0096 | +0.0415 | 43.4% | 56.6% | +0.0379 | -0.0076 |

### pool_trained

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_trained | rkl | quad=HH | 190 | +0.0113 | 67.4% | 32.6% | +0.0246 | -0.0160 |
| rkl | 1 | pool_trained | fkl | quad=HH | 190 | +0.0075 | 60.5% | 39.5% | +0.0320 | -0.0303 |
| rkl | 1 | pool_trained | rkl | quad=HL | 190 | +0.0824 | 70.5% | 29.5% | +0.1346 | -0.0426 |
| rkl | 1 | pool_trained | fkl | quad=HL | 190 | +0.0101 | 58.4% | 41.6% | +0.0598 | -0.0597 |
| rkl | 1 | pool_trained | rkl | quad=LH | 190 | +0.0047 | 71.6% | 28.4% | +0.0102 | -0.0092 |
| rkl | 1 | pool_trained | fkl | quad=LH | 190 | +0.0183 | 55.3% | 44.7% | +0.0634 | -0.0373 |
| rkl | 1 | pool_trained | rkl | quad=LL | 190 | +0.0020 | 67.9% | 31.6% | +0.0054 | -0.0053 |
| rkl | 1 | pool_trained | fkl | quad=LL | 190 | -0.0134 | 43.2% | 56.3% | +0.0482 | -0.0607 |
| rkl | 1 | pool_trained | rkl | top1match=True | 418 | +0.0117 | 69.6% | 30.4% | +0.0208 | -0.0091 |
| rkl | 1 | pool_trained | fkl | top1match=True | 418 | +0.0022 | 52.4% | 47.6% | +0.0310 | -0.0295 |
| rkl | 1 | pool_trained | rkl | top1match=False | 342 | +0.0414 | 69.0% | 30.7% | +0.0729 | -0.0289 |
| rkl | 1 | pool_trained | fkl | top1match=False | 342 | +0.0098 | 56.7% | 43.0% | +0.0728 | -0.0734 |
| rkl | 2 | pool_trained | rkl | quad=HH | 190 | +0.0255 | 75.8% | 24.2% | +0.0378 | -0.0131 |
| rkl | 2 | pool_trained | fkl | quad=HH | 190 | +0.0134 | 56.3% | 43.7% | +0.0462 | -0.0288 |
| rkl | 2 | pool_trained | rkl | quad=HL | 190 | +0.1413 | 82.6% | 17.4% | +0.1777 | -0.0319 |
| rkl | 2 | pool_trained | fkl | quad=HL | 190 | +0.0359 | 65.3% | 34.7% | +0.0847 | -0.0557 |
| rkl | 2 | pool_trained | rkl | quad=LH | 190 | +0.0094 | 78.4% | 21.6% | +0.0142 | -0.0080 |
| rkl | 2 | pool_trained | fkl | quad=LH | 190 | +0.0173 | 55.3% | 44.7% | +0.0693 | -0.0470 |
| rkl | 2 | pool_trained | rkl | quad=LL | 190 | +0.0066 | 75.8% | 23.7% | +0.0093 | -0.0021 |
| rkl | 2 | pool_trained | fkl | quad=LL | 190 | -0.0207 | 39.5% | 60.0% | +0.0576 | -0.0724 |
| rkl | 2 | pool_trained | rkl | top1match=True | 418 | +0.0205 | 78.5% | 21.5% | +0.0277 | -0.0060 |
| rkl | 2 | pool_trained | fkl | top1match=True | 418 | -0.0017 | 49.3% | 50.7% | +0.0308 | -0.0332 |
| rkl | 2 | pool_trained | rkl | top1match=False | 342 | +0.0765 | 77.8% | 21.9% | +0.1041 | -0.0205 |
| rkl | 2 | pool_trained | fkl | top1match=False | 342 | +0.0275 | 59.9% | 39.8% | +0.1010 | -0.0829 |
| rkl | 5 | pool_trained | rkl | quad=HH | 190 | +0.0629 | 88.4% | 11.6% | +0.0733 | -0.0165 |
| rkl | 5 | pool_trained | fkl | quad=HH | 190 | +0.0193 | 50.0% | 50.0% | +0.0839 | -0.0452 |
| rkl | 5 | pool_trained | rkl | quad=HL | 190 | +0.2990 | 92.6% | 7.4% | +0.3257 | -0.0356 |
| rkl | 5 | pool_trained | fkl | quad=HL | 190 | +0.0826 | 69.5% | 30.5% | +0.1694 | -0.1151 |
| rkl | 5 | pool_trained | rkl | quad=LH | 190 | +0.0209 | 87.9% | 12.1% | +0.0257 | -0.0134 |
| rkl | 5 | pool_trained | fkl | quad=LH | 190 | +0.0504 | 53.2% | 46.8% | +0.1618 | -0.0760 |
| rkl | 5 | pool_trained | rkl | quad=LL | 190 | +0.0126 | 85.8% | 14.2% | +0.0151 | -0.0024 |
| rkl | 5 | pool_trained | fkl | quad=LL | 190 | -0.0408 | 38.9% | 61.1% | +0.1012 | -0.1313 |
| rkl | 5 | pool_trained | rkl | top1match=True | 418 | +0.0438 | 88.0% | 12.0% | +0.0507 | -0.0068 |
| rkl | 5 | pool_trained | fkl | top1match=True | 418 | -0.0029 | 46.2% | 53.8% | +0.0609 | -0.0576 |
| rkl | 5 | pool_trained | rkl | top1match=False | 342 | +0.1662 | 89.5% | 10.5% | +0.1887 | -0.0248 |
| rkl | 5 | pool_trained | fkl | top1match=False | 342 | +0.0655 | 61.1% | 38.9% | +0.2029 | -0.1504 |
| fkl | 1 | pool_trained | rkl | quad=HH | 190 | -0.0002 | 49.5% | 50.5% | +0.0229 | -0.0227 |
| fkl | 1 | pool_trained | fkl | quad=HH | 190 | +0.0377 | 81.1% | 18.9% | +0.0505 | -0.0171 |
| fkl | 1 | pool_trained | rkl | quad=HL | 190 | +0.0193 | 50.5% | 49.5% | +0.0809 | -0.0436 |
| fkl | 1 | pool_trained | fkl | quad=HL | 190 | +0.0578 | 67.9% | 32.1% | +0.0998 | -0.0311 |
| fkl | 1 | pool_trained | rkl | quad=LH | 190 | -0.0029 | 45.3% | 54.7% | +0.0064 | -0.0106 |
| fkl | 1 | pool_trained | fkl | quad=LH | 190 | +0.1313 | 93.2% | 6.8% | +0.1426 | -0.0232 |
| fkl | 1 | pool_trained | rkl | quad=LL | 190 | -0.0009 | 41.6% | 57.4% | +0.0048 | -0.0051 |
| fkl | 1 | pool_trained | fkl | quad=LL | 190 | +0.0815 | 81.1% | 18.4% | +0.1069 | -0.0280 |
| fkl | 1 | pool_trained | rkl | top1match=True | 418 | +0.0002 | 45.2% | 54.8% | +0.0164 | -0.0131 |
| fkl | 1 | pool_trained | fkl | top1match=True | 418 | +0.0455 | 81.3% | 18.7% | +0.0604 | -0.0196 |
| fkl | 1 | pool_trained | rkl | top1match=False | 342 | +0.0082 | 48.5% | 50.9% | +0.0467 | -0.0283 |
| fkl | 1 | pool_trained | fkl | top1match=False | 342 | +0.1157 | 80.1% | 19.6% | +0.1527 | -0.0338 |
| fkl | 2 | pool_trained | rkl | quad=HH | 190 | +0.0052 | 54.7% | 45.3% | +0.0295 | -0.0241 |
| fkl | 2 | pool_trained | fkl | quad=HH | 190 | +0.0740 | 92.1% | 7.9% | +0.0816 | -0.0151 |
| fkl | 2 | pool_trained | rkl | quad=HL | 190 | +0.0331 | 54.7% | 45.3% | +0.1018 | -0.0500 |
| fkl | 2 | pool_trained | fkl | quad=HL | 190 | +0.0988 | 77.4% | 22.6% | +0.1348 | -0.0246 |
| fkl | 2 | pool_trained | rkl | quad=LH | 190 | -0.0013 | 50.5% | 49.5% | +0.0098 | -0.0125 |
| fkl | 2 | pool_trained | fkl | quad=LH | 190 | +0.2345 | 97.4% | 2.6% | +0.2417 | -0.0323 |
| fkl | 2 | pool_trained | rkl | quad=LL | 190 | -0.0014 | 45.8% | 53.7% | +0.0040 | -0.0061 |
| fkl | 2 | pool_trained | fkl | quad=LL | 190 | +0.1594 | 93.2% | 6.3% | +0.1742 | -0.0452 |
| fkl | 2 | pool_trained | rkl | top1match=True | 418 | +0.0001 | 49.0% | 51.0% | +0.0168 | -0.0159 |
| fkl | 2 | pool_trained | fkl | top1match=True | 418 | +0.0858 | 90.7% | 9.3% | +0.0969 | -0.0226 |
| fkl | 2 | pool_trained | rkl | top1match=False | 342 | +0.0196 | 54.4% | 45.3% | +0.0618 | -0.0309 |
| fkl | 2 | pool_trained | fkl | top1match=False | 342 | +0.2100 | 89.2% | 10.5% | +0.2391 | -0.0308 |
| fkl | 5 | pool_trained | rkl | quad=HH | 190 | +0.0114 | 50.5% | 49.5% | +0.0572 | -0.0354 |
| fkl | 5 | pool_trained | fkl | quad=HH | 190 | +0.1701 | 96.3% | 3.7% | +0.1771 | -0.0147 |
| fkl | 5 | pool_trained | rkl | quad=HL | 190 | +0.0690 | 56.8% | 43.2% | +0.1798 | -0.0770 |
| fkl | 5 | pool_trained | fkl | quad=HL | 190 | +0.2496 | 84.2% | 15.8% | +0.3010 | -0.0246 |
| fkl | 5 | pool_trained | rkl | quad=LH | 190 | -0.0040 | 50.0% | 50.0% | +0.0179 | -0.0259 |
| fkl | 5 | pool_trained | fkl | quad=LH | 190 | +0.5560 | 100.0% | 0.0% | +0.5560 | +nan |
| fkl | 5 | pool_trained | rkl | quad=LL | 190 | -0.0075 | 31.1% | 68.9% | +0.0081 | -0.0145 |
| fkl | 5 | pool_trained | fkl | quad=LL | 190 | +0.4045 | 98.9% | 1.1% | +0.4095 | -0.0632 |
| fkl | 5 | pool_trained | rkl | top1match=True | 418 | -0.0057 | 39.7% | 60.3% | +0.0295 | -0.0289 |
| fkl | 5 | pool_trained | fkl | top1match=True | 418 | +0.2087 | 95.0% | 5.0% | +0.2208 | -0.0209 |
| fkl | 5 | pool_trained | rkl | top1match=False | 342 | +0.0453 | 56.1% | 43.9% | +0.1156 | -0.0448 |
| fkl | 5 | pool_trained | fkl | top1match=False | 342 | +0.5117 | 94.7% | 5.3% | +0.5418 | -0.0293 |

### pool_other

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | pool_other | rkl | quad=HH | 4290 | +0.0113 | 58.8% | 41.2% | +0.0422 | -0.0327 |
| rkl | 1 | pool_other | fkl | quad=HH | 4290 | +0.0047 | 55.3% | 44.7% | +0.0329 | -0.0303 |
| rkl | 1 | pool_other | rkl | quad=HL | 2060 | +0.0211 | 58.2% | 41.8% | +0.0897 | -0.0744 |
| rkl | 1 | pool_other | fkl | quad=HL | 2060 | +0.0074 | 56.6% | 43.4% | +0.0448 | -0.0413 |
| rkl | 1 | pool_other | rkl | quad=LH | 2699 | +0.0043 | 54.8% | 44.7% | +0.0224 | -0.0179 |
| rkl | 1 | pool_other | fkl | quad=LH | 2699 | +0.0089 | 52.9% | 47.1% | +0.0654 | -0.0544 |
| rkl | 1 | pool_other | rkl | quad=LL | 9212 | +0.0103 | 54.6% | 42.4% | +0.0666 | -0.0614 |
| rkl | 1 | pool_other | fkl | quad=LL | 9212 | +0.0033 | 52.8% | 44.1% | +0.0528 | -0.0557 |
| rkl | 1 | pool_other | rkl | quad=floor<0.2 | 67782 | +0.0001 | 57.9% | 41.7% | +0.0010 | -0.0013 |
| rkl | 1 | pool_other | fkl | quad=floor<0.2 | 67782 | -0.0001 | 44.0% | 55.2% | +0.0011 | -0.0011 |
| rkl | 1 | pool_other | rkl | top1match=True | 76139 | +0.0012 | 57.8% | 41.7% | +0.0071 | -0.0069 |
| rkl | 1 | pool_other | fkl | top1match=True | 76139 | +0.0000 | 45.1% | 54.0% | +0.0043 | -0.0035 |
| rkl | 1 | pool_other | rkl | top1match=False | 9904 | +0.0111 | 55.2% | 43.0% | +0.0570 | -0.0473 |
| rkl | 1 | pool_other | fkl | top1match=False | 9904 | +0.0080 | 53.9% | 44.6% | +0.0685 | -0.0649 |
| rkl | 2 | pool_other | rkl | quad=HH | 4290 | +0.0266 | 66.5% | 33.5% | +0.0566 | -0.0331 |
| rkl | 2 | pool_other | fkl | quad=HH | 4290 | +0.0093 | 57.8% | 42.2% | +0.0412 | -0.0343 |
| rkl | 2 | pool_other | rkl | quad=HL | 2060 | +0.0513 | 68.5% | 31.5% | +0.1110 | -0.0786 |
| rkl | 2 | pool_other | fkl | quad=HL | 2060 | +0.0177 | 65.0% | 35.0% | +0.0540 | -0.0497 |
| rkl | 2 | pool_other | rkl | quad=LH | 2699 | +0.0090 | 53.6% | 45.9% | +0.0309 | -0.0166 |
| rkl | 2 | pool_other | fkl | quad=LH | 2699 | +0.0100 | 48.5% | 51.4% | +0.0839 | -0.0598 |
| rkl | 2 | pool_other | rkl | quad=LL | 9212 | +0.0174 | 57.9% | 40.2% | +0.0718 | -0.0603 |
| rkl | 2 | pool_other | fkl | quad=LL | 9212 | -0.0010 | 54.4% | 43.5% | +0.0514 | -0.0665 |
| rkl | 2 | pool_other | rkl | quad=floor<0.2 | 67782 | +0.0003 | 66.9% | 32.8% | +0.0012 | -0.0013 |
| rkl | 2 | pool_other | fkl | quad=floor<0.2 | 67782 | -0.0003 | 37.5% | 61.9% | +0.0012 | -0.0012 |
| rkl | 2 | pool_other | rkl | top1match=True | 76139 | +0.0031 | 66.6% | 33.1% | +0.0081 | -0.0070 |
| rkl | 2 | pool_other | fkl | top1match=True | 76139 | -0.0001 | 39.7% | 59.7% | +0.0052 | -0.0037 |
| rkl | 2 | pool_other | rkl | top1match=False | 9904 | +0.0194 | 57.6% | 41.1% | +0.0681 | -0.0482 |
| rkl | 2 | pool_other | fkl | top1match=False | 9904 | +0.0085 | 54.2% | 44.7% | +0.0775 | -0.0748 |
| rkl | 5 | pool_other | rkl | quad=HH | 4290 | +0.0626 | 72.1% | 27.9% | +0.1045 | -0.0457 |
| rkl | 5 | pool_other | fkl | quad=HH | 4290 | +0.0237 | 59.3% | 40.7% | +0.0754 | -0.0515 |
| rkl | 5 | pool_other | rkl | quad=HL | 2060 | +0.1177 | 74.0% | 26.0% | +0.1977 | -0.1099 |
| rkl | 5 | pool_other | fkl | quad=HL | 2060 | +0.0406 | 70.5% | 29.5% | +0.0887 | -0.0741 |
| rkl | 5 | pool_other | rkl | quad=LH | 2699 | +0.0178 | 55.4% | 44.3% | +0.0519 | -0.0246 |
| rkl | 5 | pool_other | fkl | quad=LH | 2699 | +0.0236 | 47.6% | 52.4% | +0.1536 | -0.0944 |
| rkl | 5 | pool_other | rkl | quad=LL | 9212 | +0.0488 | 61.6% | 37.0% | +0.1190 | -0.0665 |
| rkl | 5 | pool_other | fkl | quad=LL | 9212 | -0.0012 | 56.7% | 42.1% | +0.0739 | -0.1023 |
| rkl | 5 | pool_other | rkl | quad=floor<0.2 | 67782 | +0.0008 | 72.2% | 27.7% | +0.0018 | -0.0017 |
| rkl | 5 | pool_other | fkl | quad=floor<0.2 | 67782 | -0.0006 | 35.7% | 64.1% | +0.0018 | -0.0019 |
| rkl | 5 | pool_other | rkl | top1match=True | 76139 | +0.0074 | 71.9% | 27.9% | +0.0134 | -0.0082 |
| rkl | 5 | pool_other | fkl | top1match=True | 76139 | -0.0001 | 38.4% | 61.4% | +0.0083 | -0.0054 |
| rkl | 5 | pool_other | rkl | top1match=False | 9904 | +0.0510 | 60.1% | 39.1% | +0.1231 | -0.0587 |
| rkl | 5 | pool_other | fkl | top1match=False | 9904 | +0.0210 | 55.3% | 44.1% | +0.1283 | -0.1134 |
| fkl | 1 | pool_other | rkl | quad=HH | 4290 | +0.0123 | 59.4% | 40.6% | +0.0428 | -0.0324 |
| fkl | 1 | pool_other | fkl | quad=HH | 4290 | +0.0255 | 71.2% | 28.8% | +0.0455 | -0.0239 |
| fkl | 1 | pool_other | rkl | quad=HL | 2060 | +0.0147 | 51.2% | 48.7% | +0.0963 | -0.0710 |
| fkl | 1 | pool_other | fkl | quad=HL | 2060 | +0.0160 | 54.3% | 45.6% | +0.0578 | -0.0337 |
| fkl | 1 | pool_other | rkl | quad=LH | 2699 | +0.0097 | 70.1% | 29.7% | +0.0232 | -0.0224 |
| fkl | 1 | pool_other | fkl | quad=LH | 2699 | +0.0842 | 81.5% | 18.5% | +0.1131 | -0.0432 |
| fkl | 1 | pool_other | rkl | quad=LL | 9212 | +0.0045 | 52.6% | 45.4% | +0.0642 | -0.0646 |
| fkl | 1 | pool_other | fkl | quad=LL | 9212 | +0.0344 | 58.0% | 39.6% | +0.0848 | -0.0376 |
| fkl | 1 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0005 | 32.8% | 67.0% | +0.0012 | -0.0013 |
| fkl | 1 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0006 | 65.8% | 33.7% | +0.0016 | -0.0012 |
| fkl | 1 | pool_other | rkl | top1match=True | 76139 | -0.0010 | 34.7% | 65.1% | +0.0088 | -0.0062 |
| fkl | 1 | pool_other | fkl | top1match=True | 76139 | +0.0023 | 65.0% | 34.5% | +0.0055 | -0.0039 |
| fkl | 1 | pool_other | rkl | top1match=False | 9904 | +0.0194 | 62.6% | 36.1% | +0.0581 | -0.0469 |
| fkl | 1 | pool_other | fkl | top1match=False | 9904 | +0.0562 | 69.5% | 29.3% | +0.1021 | -0.0505 |
| fkl | 2 | pool_other | rkl | quad=HH | 4290 | +0.0265 | 65.8% | 34.2% | +0.0583 | -0.0347 |
| fkl | 2 | pool_other | fkl | quad=HH | 4290 | +0.0514 | 80.6% | 19.4% | +0.0696 | -0.0242 |
| fkl | 2 | pool_other | rkl | quad=HL | 2060 | +0.0255 | 52.5% | 47.5% | +0.1117 | -0.0698 |
| fkl | 2 | pool_other | fkl | quad=HL | 2060 | +0.0280 | 57.1% | 42.9% | +0.0732 | -0.0322 |
| fkl | 2 | pool_other | rkl | quad=LH | 2699 | +0.0199 | 80.0% | 19.9% | +0.0311 | -0.0252 |
| fkl | 2 | pool_other | fkl | quad=LH | 2699 | +0.1654 | 91.4% | 8.6% | +0.1844 | -0.0378 |
| fkl | 2 | pool_other | rkl | quad=LL | 9212 | +0.0086 | 55.0% | 43.9% | +0.0725 | -0.0713 |
| fkl | 2 | pool_other | fkl | quad=LL | 9212 | +0.0632 | 61.5% | 37.1% | +0.1223 | -0.0324 |
| fkl | 2 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0008 | 28.3% | 71.6% | +0.0014 | -0.0016 |
| fkl | 2 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0012 | 66.2% | 33.6% | +0.0025 | -0.0013 |
| fkl | 2 | pool_other | rkl | top1match=True | 76139 | -0.0015 | 30.7% | 69.2% | +0.0104 | -0.0068 |
| fkl | 2 | pool_other | fkl | top1match=True | 76139 | +0.0042 | 65.6% | 34.1% | +0.0084 | -0.0037 |
| fkl | 2 | pool_other | rkl | top1match=False | 9904 | +0.0364 | 70.5% | 28.8% | +0.0721 | -0.0500 |
| fkl | 2 | pool_other | fkl | top1match=False | 9904 | +0.1075 | 77.5% | 21.7% | +0.1518 | -0.0466 |
| fkl | 5 | pool_other | rkl | quad=HH | 4290 | +0.0651 | 70.9% | 29.1% | +0.1110 | -0.0463 |
| fkl | 5 | pool_other | fkl | quad=HH | 4290 | +0.1236 | 87.6% | 12.4% | +0.1454 | -0.0304 |
| fkl | 5 | pool_other | rkl | quad=HL | 2060 | +0.0626 | 54.4% | 45.6% | +0.2002 | -0.1013 |
| fkl | 5 | pool_other | fkl | quad=HL | 2060 | +0.0665 | 61.0% | 39.0% | +0.1372 | -0.0439 |
| fkl | 5 | pool_other | rkl | quad=LH | 2699 | +0.0481 | 85.4% | 14.6% | +0.0626 | -0.0363 |
| fkl | 5 | pool_other | fkl | quad=LH | 2699 | +0.4007 | 98.3% | 1.7% | +0.4082 | -0.0370 |
| fkl | 5 | pool_other | rkl | quad=LL | 9212 | +0.0171 | 56.8% | 42.9% | +0.1114 | -0.1078 |
| fkl | 5 | pool_other | fkl | quad=LL | 9212 | +0.1501 | 65.6% | 34.0% | +0.2485 | -0.0378 |
| fkl | 5 | pool_other | rkl | quad=floor<0.2 | 67782 | -0.0020 | 23.9% | 76.1% | +0.0021 | -0.0033 |
| fkl | 5 | pool_other | fkl | quad=floor<0.2 | 67782 | +0.0029 | 62.2% | 37.7% | +0.0057 | -0.0018 |
| fkl | 5 | pool_other | rkl | top1match=True | 76139 | -0.0038 | 26.6% | 73.4% | +0.0163 | -0.0110 |
| fkl | 5 | pool_other | fkl | top1match=True | 76139 | +0.0101 | 62.3% | 37.6% | +0.0192 | -0.0049 |
| fkl | 5 | pool_other | rkl | top1match=False | 9904 | +0.0855 | 77.4% | 22.4% | +0.1296 | -0.0660 |
| fkl | 5 | pool_other | fkl | top1match=False | 9904 | +0.2579 | 85.5% | 14.3% | +0.3108 | -0.0544 |

### heldout_student

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0010 | 56.5% | 43.1% | +0.0064 | -0.0061 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0002 | 43.9% | 55.3% | +0.0035 | -0.0024 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0040 | 53.6% | 45.0% | +0.0276 | -0.0240 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0014 | 50.2% | 48.5% | +0.0276 | -0.0258 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0053 | 52.4% | 46.0% | +0.0292 | -0.0217 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | -0.0007 | 49.5% | 49.3% | +0.0364 | -0.0380 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0047 | 53.9% | 45.8% | +0.0295 | -0.0245 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0012 | 49.3% | 50.6% | +0.0400 | -0.0367 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0073 | 54.9% | 44.9% | +0.0336 | -0.0248 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0036 | 51.5% | 48.4% | +0.0417 | -0.0369 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0074 | 55.5% | 44.4% | +0.0318 | -0.0230 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0056 | 52.7% | 47.3% | +0.0424 | -0.0354 |
| rkl | 1 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0077 | 55.5% | 44.5% | +0.0326 | -0.0233 |
| rkl | 1 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0066 | 55.8% | 44.2% | +0.0386 | -0.0337 |
| rkl | 1 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0126 | 58.6% | 41.4% | +0.0474 | -0.0365 |
| rkl | 1 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0073 | 56.9% | 43.1% | +0.0339 | -0.0278 |
| rkl | 1 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0153 | 56.8% | 43.2% | +0.0629 | -0.0474 |
| rkl | 1 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0048 | 53.6% | 46.2% | +0.0364 | -0.0319 |
| rkl | 1 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0114 | 55.7% | 43.8% | +0.0635 | -0.0547 |
| rkl | 1 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0030 | 53.4% | 45.9% | +0.0366 | -0.0361 |
| rkl | 1 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0059 | 56.0% | 43.4% | +0.0444 | -0.0437 |
| rkl | 1 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0013 | 52.5% | 46.7% | +0.0337 | -0.0352 |
| rkl | 1 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0003 | 55.7% | 43.7% | +0.0019 | -0.0018 |
| rkl | 1 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0001 | 43.8% | 55.4% | +0.0065 | -0.0049 |
| rkl | 1 | heldout_student | rkl | top1match=True | 107227 | +0.0009 | 56.0% | 43.5% | +0.0066 | -0.0064 |
| rkl | 1 | heldout_student | fkl | top1match=True | 107227 | -0.0001 | 44.7% | 54.6% | +0.0045 | -0.0038 |
| rkl | 1 | heldout_student | rkl | top1match=False | 14932 | +0.0116 | 54.3% | 44.5% | +0.0556 | -0.0417 |
| rkl | 1 | heldout_student | fkl | top1match=False | 14932 | +0.0063 | 53.0% | 45.9% | +0.0657 | -0.0620 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0023 | 65.1% | 34.6% | +0.0068 | -0.0061 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0003 | 37.9% | 61.5% | +0.0043 | -0.0022 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0105 | 55.1% | 43.9% | +0.0357 | -0.0209 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0002 | 47.5% | 51.6% | +0.0320 | -0.0291 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0084 | 54.3% | 44.6% | +0.0338 | -0.0223 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | -0.0043 | 47.3% | 51.9% | +0.0391 | -0.0440 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0113 | 56.4% | 43.3% | +0.0379 | -0.0232 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0008 | 49.1% | 50.8% | +0.0442 | -0.0412 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0152 | 58.9% | 40.8% | +0.0419 | -0.0232 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0056 | 51.3% | 48.6% | +0.0501 | -0.0414 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0173 | 62.1% | 37.8% | +0.0418 | -0.0229 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0097 | 53.6% | 46.4% | +0.0523 | -0.0397 |
| rkl | 2 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0171 | 64.5% | 35.5% | +0.0427 | -0.0295 |
| rkl | 2 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0155 | 57.9% | 42.1% | +0.0533 | -0.0365 |
| rkl | 2 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0343 | 70.7% | 29.3% | +0.0641 | -0.0376 |
| rkl | 2 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0172 | 65.6% | 34.4% | +0.0424 | -0.0309 |
| rkl | 2 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0323 | 65.6% | 34.3% | +0.0748 | -0.0488 |
| rkl | 2 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0098 | 57.8% | 42.1% | +0.0434 | -0.0363 |
| rkl | 2 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0216 | 61.8% | 37.7% | +0.0702 | -0.0579 |
| rkl | 2 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0062 | 55.9% | 43.6% | +0.0414 | -0.0389 |
| rkl | 2 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0152 | 60.4% | 39.1% | +0.0510 | -0.0399 |
| rkl | 2 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0021 | 53.4% | 46.0% | +0.0370 | -0.0385 |
| rkl | 2 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0006 | 63.1% | 36.5% | +0.0021 | -0.0019 |
| rkl | 2 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | -0.0006 | 37.3% | 62.2% | +0.0077 | -0.0056 |
| rkl | 2 | heldout_student | rkl | top1match=True | 107227 | +0.0027 | 63.7% | 36.0% | +0.0076 | -0.0061 |
| rkl | 2 | heldout_student | fkl | top1match=True | 107227 | -0.0003 | 39.1% | 60.4% | +0.0053 | -0.0040 |
| rkl | 2 | heldout_student | rkl | top1match=False | 14932 | +0.0206 | 57.9% | 41.2% | +0.0655 | -0.0419 |
| rkl | 2 | heldout_student | fkl | top1match=False | 14932 | +0.0083 | 54.3% | 44.8% | +0.0743 | -0.0715 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | +0.0054 | 70.1% | 29.8% | +0.0108 | -0.0072 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0007 | 35.3% | 64.5% | +0.0073 | -0.0029 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0228 | 56.3% | 43.3% | +0.0586 | -0.0235 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | -0.0003 | 46.2% | 53.4% | +0.0488 | -0.0428 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0214 | 55.5% | 44.0% | +0.0573 | -0.0237 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | -0.0056 | 45.8% | 53.8% | +0.0617 | -0.0629 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0280 | 58.8% | 41.1% | +0.0677 | -0.0287 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0057 | 48.0% | 52.0% | +0.0778 | -0.0610 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0347 | 63.0% | 36.8% | +0.0729 | -0.0307 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0170 | 51.6% | 48.4% | +0.0908 | -0.0619 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0433 | 66.8% | 33.1% | +0.0797 | -0.0301 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0293 | 56.4% | 43.6% | +0.0985 | -0.0603 |
| rkl | 5 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0496 | 72.4% | 27.6% | +0.0830 | -0.0381 |
| rkl | 5 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0416 | 63.0% | 37.0% | +0.0981 | -0.0546 |
| rkl | 5 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0885 | 77.6% | 22.4% | +0.1282 | -0.0493 |
| rkl | 5 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0460 | 71.4% | 28.6% | +0.0810 | -0.0416 |
| rkl | 5 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0773 | 71.9% | 28.1% | +0.1309 | -0.0597 |
| rkl | 5 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0274 | 61.1% | 38.9% | +0.0756 | -0.0483 |
| rkl | 5 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0504 | 66.4% | 33.5% | +0.1122 | -0.0722 |
| rkl | 5 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0136 | 57.8% | 42.0% | +0.0642 | -0.0558 |
| rkl | 5 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0354 | 65.7% | 34.1% | +0.0806 | -0.0512 |
| rkl | 5 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0077 | 55.2% | 44.5% | +0.0594 | -0.0564 |
| rkl | 5 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | +0.0016 | 67.3% | 32.6% | +0.0034 | -0.0022 |
| rkl | 5 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | -0.0007 | 34.2% | 65.6% | +0.0140 | -0.0083 |
| rkl | 5 | heldout_student | rkl | top1match=True | 107227 | +0.0066 | 68.3% | 31.6% | +0.0128 | -0.0066 |
| rkl | 5 | heldout_student | fkl | top1match=True | 107227 | -0.0003 | 36.6% | 63.2% | +0.0089 | -0.0057 |
| rkl | 5 | heldout_student | rkl | top1match=False | 14932 | +0.0479 | 61.1% | 38.5% | +0.1118 | -0.0531 |
| rkl | 5 | heldout_student | fkl | top1match=False | 14932 | +0.0244 | 55.9% | 43.6% | +0.1261 | -0.1056 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | -0.0002 | 34.5% | 65.2% | +0.0089 | -0.0051 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0009 | 65.9% | 33.6% | +0.0030 | -0.0033 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0016 | 55.2% | 44.1% | +0.0254 | -0.0282 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0154 | 64.8% | 34.4% | +0.0364 | -0.0237 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0039 | 57.0% | 42.2% | +0.0257 | -0.0254 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0271 | 65.3% | 34.1% | +0.0561 | -0.0279 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0039 | 57.8% | 42.0% | +0.0276 | -0.0286 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0322 | 69.6% | 30.4% | +0.0587 | -0.0285 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0083 | 60.5% | 39.3% | +0.0318 | -0.0279 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0402 | 72.4% | 27.6% | +0.0662 | -0.0280 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0106 | 62.9% | 37.1% | +0.0317 | -0.0252 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0470 | 77.0% | 23.0% | +0.0682 | -0.0241 |
| fkl | 1 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0138 | 66.7% | 33.3% | +0.0322 | -0.0230 |
| fkl | 1 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0441 | 80.3% | 19.7% | +0.0595 | -0.0186 |
| fkl | 1 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0119 | 56.8% | 43.2% | +0.0483 | -0.0361 |
| fkl | 1 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0172 | 66.8% | 33.2% | +0.0385 | -0.0257 |
| fkl | 1 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0108 | 54.1% | 45.9% | +0.0610 | -0.0484 |
| fkl | 1 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0194 | 63.4% | 36.6% | +0.0469 | -0.0282 |
| fkl | 1 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0080 | 51.3% | 48.2% | +0.0656 | -0.0532 |
| fkl | 1 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0176 | 59.7% | 39.7% | +0.0498 | -0.0304 |
| fkl | 1 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0030 | 50.2% | 49.4% | +0.0477 | -0.0424 |
| fkl | 1 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0195 | 59.4% | 39.9% | +0.0494 | -0.0248 |
| fkl | 1 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | -0.0001 | 38.0% | 61.7% | +0.0026 | -0.0018 |
| fkl | 1 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0063 | 68.3% | 31.3% | +0.0107 | -0.0032 |
| fkl | 1 | heldout_student | rkl | top1match=True | 107227 | -0.0010 | 37.8% | 62.0% | +0.0074 | -0.0061 |
| fkl | 1 | heldout_student | fkl | top1match=True | 107227 | +0.0025 | 66.4% | 33.2% | +0.0058 | -0.0040 |
| fkl | 1 | heldout_student | rkl | top1match=False | 14932 | +0.0176 | 62.0% | 37.2% | +0.0545 | -0.0436 |
| fkl | 1 | heldout_student | fkl | top1match=False | 14932 | +0.0531 | 69.6% | 29.6% | +0.0966 | -0.0478 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | -0.0003 | 30.3% | 69.6% | +0.0114 | -0.0055 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0017 | 66.5% | 33.3% | +0.0042 | -0.0032 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0052 | 57.5% | 42.2% | +0.0303 | -0.0291 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0301 | 69.3% | 30.3% | +0.0530 | -0.0217 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0073 | 59.9% | 39.7% | +0.0302 | -0.0273 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.0494 | 71.7% | 28.1% | +0.0788 | -0.0254 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0089 | 61.6% | 38.4% | +0.0332 | -0.0299 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.0612 | 76.8% | 23.2% | +0.0873 | -0.0254 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0159 | 64.9% | 35.0% | +0.0405 | -0.0297 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.0774 | 80.9% | 19.1% | +0.1014 | -0.0245 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0237 | 72.0% | 28.0% | +0.0428 | -0.0254 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.0899 | 87.5% | 12.5% | +0.1062 | -0.0234 |
| fkl | 2 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0388 | 80.3% | 19.7% | +0.0552 | -0.0280 |
| fkl | 2 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.0915 | 93.0% | 7.0% | +0.0996 | -0.0172 |
| fkl | 2 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0325 | 66.4% | 33.6% | +0.0667 | -0.0350 |
| fkl | 2 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0394 | 76.1% | 23.9% | +0.0602 | -0.0273 |
| fkl | 2 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0248 | 59.7% | 40.3% | +0.0747 | -0.0490 |
| fkl | 2 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0396 | 71.9% | 28.1% | +0.0658 | -0.0275 |
| fkl | 2 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0153 | 53.6% | 46.2% | +0.0761 | -0.0550 |
| fkl | 2 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0343 | 65.1% | 34.7% | +0.0682 | -0.0291 |
| fkl | 2 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0068 | 50.0% | 49.7% | +0.0584 | -0.0450 |
| fkl | 2 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0370 | 62.6% | 37.0% | +0.0725 | -0.0229 |
| fkl | 2 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | -0.0002 | 35.0% | 64.9% | +0.0037 | -0.0022 |
| fkl | 2 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0117 | 69.8% | 30.0% | +0.0177 | -0.0022 |
| fkl | 2 | heldout_student | rkl | top1match=True | 107227 | -0.0013 | 34.5% | 65.4% | +0.0089 | -0.0067 |
| fkl | 2 | heldout_student | fkl | top1match=True | 107227 | +0.0049 | 67.8% | 32.0% | +0.0091 | -0.0038 |
| fkl | 2 | heldout_student | rkl | top1match=False | 14932 | +0.0331 | 69.5% | 30.0% | +0.0671 | -0.0451 |
| fkl | 2 | heldout_student | fkl | top1match=False | 14932 | +0.1009 | 78.2% | 21.5% | +0.1413 | -0.0441 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0-0.2 | 90400 | -0.0005 | 25.8% | 74.1% | +0.0200 | -0.0077 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0-0.2 | 90400 | +0.0043 | 62.0% | 38.0% | +0.0092 | -0.0036 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.2-0.5 | 8130 | +0.0102 | 58.6% | 41.3% | +0.0480 | -0.0433 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.2-0.5 | 8130 | +0.0711 | 73.4% | 26.4% | +0.1065 | -0.0271 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.5-0.8 | 8014 | +0.0188 | 64.3% | 35.6% | +0.0513 | -0.0399 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.5-0.8 | 8014 | +0.1218 | 78.9% | 21.1% | +0.1611 | -0.0249 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=0.8-1 | 3283 | +0.0250 | 64.5% | 35.5% | +0.0617 | -0.0417 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=0.8-1 | 3283 | +0.1466 | 84.1% | 15.9% | +0.1794 | -0.0277 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=1-1.5 | 5972 | +0.0371 | 69.2% | 30.8% | +0.0715 | -0.0400 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=1-1.5 | 5972 | +0.1875 | 88.0% | 12.0% | +0.2166 | -0.0261 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=1.5-3 | 6030 | +0.0618 | 79.7% | 20.3% | +0.0857 | -0.0322 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=1.5-3 | 6030 | +0.2220 | 94.2% | 5.8% | +0.2373 | -0.0265 |
| fkl | 5 | heldout_student | rkl | teacher_entropy=>=3 | 330 | +0.0948 | 90.6% | 9.4% | +0.1080 | -0.0326 |
| fkl | 5 | heldout_student | fkl | teacher_entropy=>=3 | 330 | +0.2240 | 98.5% | 1.5% | +0.2277 | -0.0168 |
| fkl | 5 | heldout_student | rkl | student_top1=0-0.3 | 1475 | +0.0812 | 75.3% | 24.7% | +0.1240 | -0.0490 |
| fkl | 5 | heldout_student | fkl | student_top1=0-0.3 | 1475 | +0.0952 | 85.1% | 14.9% | +0.1184 | -0.0368 |
| fkl | 5 | heldout_student | rkl | student_top1=0.3-0.5 | 5337 | +0.0575 | 64.3% | 35.7% | +0.1254 | -0.0647 |
| fkl | 5 | heldout_student | fkl | student_top1=0.3-0.5 | 5337 | +0.0944 | 77.2% | 22.8% | +0.1326 | -0.0350 |
| fkl | 5 | heldout_student | rkl | student_top1=0.5-0.7 | 7893 | +0.0379 | 56.1% | 43.8% | +0.1204 | -0.0675 |
| fkl | 5 | heldout_student | fkl | student_top1=0.5-0.7 | 7893 | +0.0838 | 69.8% | 30.1% | +0.1343 | -0.0328 |
| fkl | 5 | heldout_student | rkl | student_top1=0.7-0.9 | 9293 | +0.0202 | 51.2% | 48.7% | +0.1019 | -0.0656 |
| fkl | 5 | heldout_student | fkl | student_top1=0.7-0.9 | 9293 | +0.0901 | 66.8% | 33.0% | +0.1479 | -0.0264 |
| fkl | 5 | heldout_student | rkl | student_top1=0.9-1.01 | 98161 | -0.0002 | 31.5% | 68.5% | +0.0079 | -0.0039 |
| fkl | 5 | heldout_student | fkl | student_top1=0.9-1.01 | 98161 | +0.0287 | 66.5% | 33.5% | +0.0440 | -0.0018 |
| fkl | 5 | heldout_student | rkl | top1match=True | 107227 | -0.0027 | 30.8% | 69.2% | +0.0139 | -0.0101 |
| fkl | 5 | heldout_student | fkl | top1match=True | 107227 | +0.0121 | 64.8% | 35.2% | +0.0211 | -0.0046 |
| fkl | 5 | heldout_student | rkl | top1match=False | 14932 | +0.0794 | 77.9% | 21.9% | +0.1179 | -0.0571 |
| fkl | 5 | heldout_student | fkl | top1match=False | 14932 | +0.2454 | 86.5% | 13.4% | +0.2908 | -0.0465 |

### heldout_teacher

| arm | step | 域 | 通道 | 分层 | n | 均值 | 变好% | 变差% | 好均 | 差均 |
|---|---|---|---|---|---|---|---|---|---|---|
| rkl | 1 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0024 | 58.3% | 41.6% | +0.0166 | -0.0176 |
| rkl | 1 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0003 | 50.9% | 48.1% | +0.0101 | -0.0102 |
| rkl | 1 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0024 | 61.0% | 38.9% | +0.0161 | -0.0192 |
| rkl | 1 | heldout_teacher | fkl | bench=aime25 | 856677 | -0.0000 | 50.6% | 48.5% | +0.0101 | -0.0106 |
| rkl | 1 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0025 | 60.2% | 39.5% | +0.0162 | -0.0184 |
| rkl | 1 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0001 | 49.3% | 49.3% | +0.0107 | -0.0105 |
| rkl | 1 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0016 | 61.4% | 38.4% | +0.0106 | -0.0129 |
| rkl | 1 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0002 | 50.0% | 48.7% | +0.0039 | -0.0036 |
| rkl | 1 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0045 | 56.1% | 43.7% | +0.0342 | -0.0337 |
| rkl | 1 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0003 | 52.6% | 46.6% | +0.0230 | -0.0252 |
| rkl | 1 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0040 | 55.6% | 44.1% | +0.0315 | -0.0306 |
| rkl | 1 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | -0.0006 | 51.9% | 47.3% | +0.0264 | -0.0302 |
| rkl | 1 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0047 | 55.4% | 44.6% | +0.0339 | -0.0316 |
| rkl | 1 | heldout_teacher | fkl | ht=0.8-1 | 73948 | -0.0001 | 51.4% | 48.5% | +0.0278 | -0.0297 |
| rkl | 1 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0051 | 55.2% | 44.8% | +0.0336 | -0.0300 |
| rkl | 1 | heldout_teacher | fkl | ht=1-1.5 | 128072 | -0.0001 | 50.6% | 49.4% | +0.0291 | -0.0300 |
| rkl | 1 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0047 | 54.9% | 45.1% | +0.0306 | -0.0269 |
| rkl | 1 | heldout_teacher | fkl | ht=1.5-3 | 83556 | -0.0001 | 49.8% | 50.2% | +0.0282 | -0.0281 |
| rkl | 1 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0005 | 51.0% | 49.0% | +0.0240 | -0.0239 |
| rkl | 1 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0046 | 48.0% | 52.0% | +0.0247 | -0.0317 |
| rkl | 2 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0050 | 69.2% | 30.7% | +0.0167 | -0.0215 |
| rkl | 2 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0001 | 53.2% | 46.1% | +0.0101 | -0.0114 |
| rkl | 2 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0052 | 70.4% | 29.5% | +0.0167 | -0.0221 |
| rkl | 2 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0000 | 52.7% | 46.6% | +0.0103 | -0.0115 |
| rkl | 2 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0053 | 70.0% | 29.8% | +0.0168 | -0.0216 |
| rkl | 2 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0001 | 50.0% | 49.0% | +0.0111 | -0.0112 |
| rkl | 2 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0033 | 73.2% | 26.7% | +0.0104 | -0.0164 |
| rkl | 2 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0004 | 52.1% | 47.0% | +0.0041 | -0.0037 |
| rkl | 2 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0097 | 62.1% | 37.7% | +0.0369 | -0.0349 |
| rkl | 2 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0005 | 55.6% | 43.8% | +0.0229 | -0.0280 |
| rkl | 2 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0084 | 60.8% | 38.9% | +0.0340 | -0.0317 |
| rkl | 2 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | -0.0021 | 53.7% | 45.7% | +0.0255 | -0.0345 |
| rkl | 2 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0107 | 60.3% | 39.7% | +0.0384 | -0.0314 |
| rkl | 2 | heldout_teacher | fkl | ht=0.8-1 | 73948 | -0.0008 | 52.0% | 48.0% | +0.0286 | -0.0327 |
| rkl | 2 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0114 | 60.2% | 39.8% | +0.0387 | -0.0299 |
| rkl | 2 | heldout_teacher | fkl | ht=1-1.5 | 128072 | -0.0008 | 50.6% | 49.4% | +0.0303 | -0.0326 |
| rkl | 2 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0116 | 60.8% | 39.2% | +0.0363 | -0.0267 |
| rkl | 2 | heldout_teacher | fkl | ht=1.5-3 | 83556 | -0.0002 | 49.6% | 50.4% | +0.0307 | -0.0306 |
| rkl | 2 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0071 | 55.0% | 45.0% | +0.0299 | -0.0209 |
| rkl | 2 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0028 | 47.0% | 53.0% | +0.0286 | -0.0306 |
| rkl | 5 | heldout_teacher | rkl | bench=aime24 | 846094 | +0.0122 | 78.8% | 21.1% | +0.0238 | -0.0311 |
| rkl | 5 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0001 | 56.4% | 43.4% | +0.0131 | -0.0168 |
| rkl | 5 | heldout_teacher | rkl | bench=aime25 | 856677 | +0.0126 | 79.4% | 20.5% | +0.0240 | -0.0314 |
| rkl | 5 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0001 | 56.3% | 43.5% | +0.0132 | -0.0169 |
| rkl | 5 | heldout_teacher | rkl | bench=amc23 | 501775 | +0.0125 | 78.3% | 21.6% | +0.0242 | -0.0301 |
| rkl | 5 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0001 | 51.7% | 47.9% | +0.0151 | -0.0161 |
| rkl | 5 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | +0.0078 | 83.9% | 16.1% | +0.0142 | -0.0258 |
| rkl | 5 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0009 | 56.5% | 43.2% | +0.0053 | -0.0049 |
| rkl | 5 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | +0.0230 | 67.6% | 32.3% | +0.0541 | -0.0419 |
| rkl | 5 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0008 | 57.2% | 42.6% | +0.0302 | -0.0387 |
| rkl | 5 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | +0.0207 | 65.1% | 34.8% | +0.0514 | -0.0368 |
| rkl | 5 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | -0.0046 | 53.4% | 46.3% | +0.0332 | -0.0483 |
| rkl | 5 | heldout_teacher | rkl | ht=0.8-1 | 73948 | +0.0264 | 65.2% | 34.8% | +0.0604 | -0.0373 |
| rkl | 5 | heldout_teacher | fkl | ht=0.8-1 | 73948 | -0.0021 | 50.5% | 49.4% | +0.0400 | -0.0452 |
| rkl | 5 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0280 | 65.1% | 34.9% | +0.0621 | -0.0357 |
| rkl | 5 | heldout_teacher | fkl | ht=1-1.5 | 128072 | -0.0023 | 48.6% | 51.4% | +0.0442 | -0.0462 |
| rkl | 5 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0290 | 66.8% | 33.2% | +0.0599 | -0.0333 |
| rkl | 5 | heldout_teacher | fkl | ht=1.5-3 | 83556 | -0.0008 | 48.0% | 52.0% | +0.0469 | -0.0448 |
| rkl | 5 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0184 | 61.7% | 38.3% | +0.0468 | -0.0276 |
| rkl | 5 | heldout_teacher | fkl | ht=>=3 | 298 | -0.0056 | 48.7% | 51.3% | +0.0376 | -0.0466 |
| fkl | 1 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0007 | 33.8% | 66.1% | +0.0245 | -0.0136 |
| fkl | 1 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0026 | 49.9% | 49.4% | +0.0132 | -0.0080 |
| fkl | 1 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0009 | 34.1% | 65.8% | +0.0242 | -0.0140 |
| fkl | 1 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0025 | 49.6% | 49.6% | +0.0134 | -0.0083 |
| fkl | 1 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0008 | 31.1% | 68.7% | +0.0267 | -0.0132 |
| fkl | 1 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0033 | 52.2% | 46.9% | +0.0139 | -0.0085 |
| fkl | 1 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0011 | 28.3% | 71.6% | +0.0188 | -0.0090 |
| fkl | 1 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0003 | 48.7% | 50.4% | +0.0043 | -0.0035 |
| fkl | 1 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0018 | 43.1% | 56.7% | +0.0377 | -0.0317 |
| fkl | 1 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0048 | 49.2% | 50.3% | +0.0301 | -0.0199 |
| fkl | 1 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0006 | 44.8% | 55.0% | +0.0344 | -0.0291 |
| fkl | 1 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0082 | 51.4% | 48.1% | +0.0366 | -0.0221 |
| fkl | 1 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0003 | 47.4% | 52.6% | +0.0341 | -0.0313 |
| fkl | 1 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0093 | 55.9% | 44.1% | +0.0352 | -0.0235 |
| fkl | 1 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0010 | 49.0% | 51.0% | +0.0338 | -0.0306 |
| fkl | 1 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0116 | 58.9% | 41.1% | +0.0366 | -0.0242 |
| fkl | 1 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0028 | 51.8% | 48.2% | +0.0308 | -0.0275 |
| fkl | 1 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0147 | 63.2% | 36.8% | +0.0365 | -0.0227 |
| fkl | 1 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0057 | 55.4% | 44.6% | +0.0270 | -0.0208 |
| fkl | 1 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0152 | 67.4% | 32.6% | +0.0339 | -0.0235 |
| fkl | 2 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0017 | 24.4% | 75.5% | +0.0351 | -0.0136 |
| fkl | 2 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0050 | 47.0% | 52.7% | +0.0184 | -0.0070 |
| fkl | 2 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0019 | 25.5% | 74.5% | +0.0335 | -0.0140 |
| fkl | 2 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0047 | 47.6% | 52.1% | +0.0180 | -0.0074 |
| fkl | 2 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0015 | 23.7% | 76.2% | +0.0370 | -0.0135 |
| fkl | 2 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0063 | 50.6% | 49.1% | +0.0195 | -0.0073 |
| fkl | 2 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0024 | 17.0% | 82.9% | +0.0303 | -0.0091 |
| fkl | 2 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0006 | 44.3% | 55.3% | +0.0055 | -0.0033 |
| fkl | 2 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0038 | 39.0% | 60.9% | +0.0428 | -0.0336 |
| fkl | 2 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0088 | 49.1% | 50.6% | +0.0377 | -0.0191 |
| fkl | 2 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0014 | 42.3% | 57.6% | +0.0385 | -0.0306 |
| fkl | 2 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0156 | 53.4% | 46.3% | +0.0465 | -0.0200 |
| fkl | 2 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0000 | 45.9% | 54.1% | +0.0393 | -0.0334 |
| fkl | 2 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0176 | 59.9% | 40.1% | +0.0444 | -0.0224 |
| fkl | 2 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0024 | 48.6% | 51.4% | +0.0390 | -0.0321 |
| fkl | 2 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0222 | 64.5% | 35.5% | +0.0469 | -0.0228 |
| fkl | 2 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0066 | 53.8% | 46.2% | +0.0366 | -0.0283 |
| fkl | 2 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0283 | 71.7% | 28.3% | +0.0479 | -0.0213 |
| fkl | 2 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0120 | 61.7% | 38.3% | +0.0330 | -0.0220 |
| fkl | 2 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0357 | 81.2% | 18.8% | +0.0488 | -0.0210 |
| fkl | 5 | heldout_teacher | rkl | bench=aime24 | 846094 | -0.0050 | 18.8% | 81.2% | +0.0591 | -0.0198 |
| fkl | 5 | heldout_teacher | fkl | bench=aime24 | 846094 | +0.0116 | 41.7% | 58.2% | +0.0380 | -0.0073 |
| fkl | 5 | heldout_teacher | rkl | bench=aime25 | 856677 | -0.0049 | 19.4% | 80.5% | +0.0576 | -0.0199 |
| fkl | 5 | heldout_teacher | fkl | bench=aime25 | 856677 | +0.0113 | 42.9% | 57.1% | +0.0365 | -0.0077 |
| fkl | 5 | heldout_teacher | rkl | bench=amc23 | 501775 | -0.0045 | 19.5% | 80.5% | +0.0610 | -0.0204 |
| fkl | 5 | heldout_teacher | fkl | bench=amc23 | 501775 | +0.0146 | 46.9% | 53.0% | +0.0400 | -0.0079 |
| fkl | 5 | heldout_teacher | rkl | ht=0-0.2 | 1596716 | -0.0067 | 9.9% | 90.1% | +0.0587 | -0.0139 |
| fkl | 5 | heldout_teacher | fkl | ht=0-0.2 | 1596716 | +0.0012 | 35.7% | 64.3% | +0.0107 | -0.0041 |
| fkl | 5 | heldout_teacher | rkl | ht=0.2-0.5 | 155797 | -0.0101 | 35.7% | 64.3% | +0.0607 | -0.0494 |
| fkl | 5 | heldout_teacher | fkl | ht=0.2-0.5 | 155797 | +0.0209 | 50.6% | 49.3% | +0.0641 | -0.0234 |
| fkl | 5 | heldout_teacher | rkl | ht=0.5-0.8 | 166159 | -0.0042 | 41.4% | 58.6% | +0.0539 | -0.0452 |
| fkl | 5 | heldout_teacher | fkl | ht=0.5-0.8 | 166159 | +0.0369 | 58.7% | 41.3% | +0.0785 | -0.0223 |
| fkl | 5 | heldout_teacher | rkl | ht=0.8-1 | 73948 | -0.0005 | 43.8% | 56.2% | +0.0595 | -0.0473 |
| fkl | 5 | heldout_teacher | fkl | ht=0.8-1 | 73948 | +0.0420 | 65.6% | 34.4% | +0.0774 | -0.0257 |
| fkl | 5 | heldout_teacher | rkl | ht=1-1.5 | 128072 | +0.0062 | 47.9% | 52.1% | +0.0615 | -0.0446 |
| fkl | 5 | heldout_teacher | fkl | ht=1-1.5 | 128072 | +0.0526 | 72.3% | 27.7% | +0.0826 | -0.0258 |
| fkl | 5 | heldout_teacher | rkl | ht=1.5-3 | 83556 | +0.0175 | 55.5% | 44.4% | +0.0615 | -0.0375 |
| fkl | 5 | heldout_teacher | fkl | ht=1.5-3 | 83556 | +0.0678 | 81.1% | 18.9% | +0.0890 | -0.0234 |
| fkl | 5 | heldout_teacher | rkl | ht=>=3 | 298 | +0.0338 | 66.8% | 33.2% | +0.0626 | -0.0242 |
| fkl | 5 | heldout_teacher | fkl | ht=>=3 | 298 | +0.0851 | 88.9% | 11.1% | +0.0979 | -0.0181 |
