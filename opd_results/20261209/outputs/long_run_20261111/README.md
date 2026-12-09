# Long-horizon fixed-pool KL runs (2026-11-11)

> 2026-11-12: the per-step `step_*.npz` files from this run were deleted
> because they only recorded 8 trajectories (disk-budget choice). The
> aggregate `metrics.jsonl`, `config.json`, `stop.json`, and the analysis
> notes are kept. The rerun with **all 64 trajectories every 8 steps** is in
> `outputs/long_run_20261112/`.

Script: `scripts/analysis/train_long_horizon_kl.py`

## 5 arms

1. `rkl` — all positions RKL = KL(p_S‖p_T)
2. `fkl` — all positions FKL = KL(p_T‖p_S)
3. `jsd` — all positions JSD(p_S, p_T)
4. `dynamic_fkl` — per step, if **any** teacher token with p_T>1% has student p_S<1%, use FKL at that position; otherwise RKL.
5. `dynamic_jsd` — same dynamic rule, but use JSD at the selected positions.

The dynamic rule is recomputed every step from the current student distribution
(teacher top-60 cache; all teacher tokens >1% are inside the top-60).

## Training

- Fixed 64 trajectories, all positions, full-vocab KL.
- lr=1e-6, AdamW, weight_decay=0.01, grad clip 1.0, bs=64 (all trajectories each step), seed=0.
- `max_steps=500`; early stop when the training objective's relative
  improvement over the last 25 steps is <1% for 25 consecutive checks
  (min 50 steps). Objective: RKL for `rkl`, FKL for `fkl`, JSD for `jsd`,
  mixed loss for the two dynamic arms.
- No model weights are saved.

## Per-step records

For the first **8** trajectories (disk budget; the previous experiments used
32, but 5×500 steps × 32 trajectories would exceed the 22G free disk):

- `u_ids` (N,120), `u_s_logp` (N,120, fp16), `u_t_logp` (N,120, fp16):
  the union of student top-60 and teacher top-60 token ids, with **both**
  student and teacher log-probabilities on the union. Padded with -1 id / 0
  logp.
- `traj_indices`, `lengths`, `offsets` for the recorded trajectories.
- `selected_mask_all` (86,803 bool), `lengths_all`, `offsets_all`,
  `traj_indices_all` for all 64 trajectories (useful for the dynamic masks).

`metrics.jsonl` every step: mean RKL, FKL, JSD, train loss, selected fraction.

## Auto-shutdown

After all five arms, the wrapper runs `/usr/bin/shutdown -h now`. Logs are in
`outputs/logs/long_run_20261111/`; each arm also writes `stop.json`.
