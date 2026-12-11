# Checkpoint curve

| step | macro | aime24 | aime25 | amc23 |
|---:|---:|---:|---:|---:|
| 000 | 13.54 | 2.50 | 5.00 | 33.12 |
| 040 | 23.47 | 10.00 | 11.67 | 48.75 |
| 050 | 23.47 | 5.83 | 15.83 | 48.75 |
| 060 | 23.82 | 10.00 | 13.33 | 48.12 |
| 070 | 24.38 | 7.50 | 15.00 | 50.62 |
| 080 | 23.40 | 11.67 | 11.67 | 46.88 |

## Consecutive changes (macro, points)

- step_000 -> step_040: +9.93
- step_040 -> step_050: +0.00
- step_050 -> step_060: +0.35
- step_060 -> step_070: +0.56
- step_070 -> step_080: -0.97

## Plateau

Earliest plateau start: **step_040** (spread 0.97 points over 5 checkpoints, values 23.40-24.38).
Checkpoints in the plateau: step_040, step_050, step_060, step_070, step_080

## Fast rise

Best checkpoint: step_070 at 24.38; gain from step_000 = +10.83 points.
- Largest interval gain: step_000 -> step_040: +9.93
- Largest interval gain: step_060 -> step_070: +0.56
- Largest interval gain: step_050 -> step_060: +0.35
80% of the total gain is reached by **step_040** (23.47, 92% of gain).
