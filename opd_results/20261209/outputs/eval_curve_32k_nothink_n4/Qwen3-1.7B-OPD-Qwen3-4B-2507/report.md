# Checkpoint curve

| step | macro | aime24 | aime25 | amc23 |
|---:|---:|---:|---:|---:|
| 000 | 20.49 | 11.67 | 9.17 | 40.62 |
| 010 | 24.51 | 15.83 | 10.83 | 46.88 |
| 020 | 36.81 | 25.00 | 19.17 | 66.25 |
| 030 | 43.82 | 35.83 | 25.00 | 70.62 |
| 040 | 47.71 | 39.17 | 23.33 | 80.62 |
| 050 | 42.99 | 34.17 | 24.17 | 70.62 |
| 060 | 46.04 | 39.17 | 25.83 | 73.12 |
| 070 | 46.46 | 39.17 | 25.83 | 74.38 |
| 080 | 45.56 | 34.17 | 27.50 | 75.00 |

## Consecutive changes (macro, points)

- step_000 -> step_010: +4.03
- step_010 -> step_020: +12.29
- step_020 -> step_030: +7.01
- step_030 -> step_040: +3.89
- step_040 -> step_050: -4.72
- step_050 -> step_060: +3.06
- step_060 -> step_070: +0.42
- step_070 -> step_080: -0.90

## Plateau

Earliest plateau start: **step_060** (spread 0.90 points over 3 checkpoints, values 45.56-46.46).
Checkpoints in the plateau: step_060, step_070, step_080

## Fast rise

Best checkpoint: step_040 at 47.71; gain from step_000 = +27.22 points.
- Largest interval gain: step_010 -> step_020: +12.29
- Largest interval gain: step_020 -> step_030: +7.01
- Largest interval gain: step_000 -> step_010: +4.03
80% of the total gain is reached by **step_030** (43.82, 86% of gain).
