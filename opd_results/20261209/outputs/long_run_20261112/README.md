# Long-horizon fixed-pool KL runs, 64-trajectory records (2026-11-12)

Script: `scripts/analysis/train_long_horizon_kl.py`
Wrapper: `scripts/analysis/run_long_horizon_64.sh`

## 5 arms

1. `rkl` — all positions RKL = KL(p_S‖p_T)
2. `fkl` — all positions FKL = KL(p_T‖p_S)
3. `jsd` — all positions JSD(p_S, p_T)
4. `dynamic_fkl` — per step, if any teacher token with p_T>1% has student
   p_S<1%, use FKL at that position; otherwise RKL.
5. `dynamic_jsd` — same dynamic rule, but use JSD at the selected positions.

## Recording (changed from the 2026-11-11 run)

- **All 64 trajectories** are recorded (the previous run recorded only the
  first 8 because of the disk budget).
- Every **8 steps**, plus step 1 and the final step 500. Because
  500 % 8 != 0, step 500 is explicitly included.
- Per recorded step, per position: union of student top-60 and teacher top-60
  ids, with both student and teacher log-probs on the union; padded to 120.
  Also `selected_mask_all`, lengths/offsets for all 64 trajectories.
- Per-arm: 64 recorded steps × ~30MB ≈ **2GB**; five arms ≈ **10GB**.
  The wrapper aborts if free disk is below 4GB before an arm.
- Early stopping is effectively disabled (`--min-steps 500`, `--patience
  1000`) so that step 500 is always recorded.
- No model weights are saved.

## Training

Same as the previous run: fixed 64 trajectories, all positions, full-vocab KL;
lr=1e-6, AdamW, weight_decay=0.01, grad clip 1.0, batch size 64 (all
trajectories each step), seed=0, max 500 steps.

## Order, disk, shutdown

`rkl → fkl → jsd → dynamic_fkl → dynamic_jsd`. RKL completes first
(~4h), then the rest (~19h total). Each arm writes `metrics.jsonl`,
`config.json`, `stop.json`, and `step_XXXX.npz` on the recording steps.
After all five succeed, the wrapper runs `/usr/bin/shutdown -h now`;
on any failure it exits without shutting down.

## Previous run

`outputs/long_run_20261111/` (record_n=8): the per-step npz files were deleted
on 2026-11-12; aggregate metrics/config/stop and the analysis notes are kept.
