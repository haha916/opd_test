#!/bin/bash
# Record position-level checkpoint logp on the fixed training pool for the
# three FKL/RKL region arms while their step_0200 checkpoints still exist.
# Output: outputs/fkl_dom_arms_20261118/<arm>/checkpoint_logp/checkpoint_logp.npz
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
POS=$REPO/outputs/fkl_dom_arms_20261118/positions_all.npz
LOG=$REPO/outputs/logs/fkl_dom_arms_20261118/checkpoint_logp_watch.log
ARMS=(fkldom2_4485 bothhigh_4485 rkldom2_4485)
mkdir -p "$(dirname "$LOG")"
echo "[$(date '+%F %T')] watcher start: ${ARMS[*]}" >> "$LOG"
deadline=$(( $(date +%s) + 86400 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  done_count=0
  for arm in "${ARMS[@]}"; do
    ckpt=$REPO/outputs/fkl_dom_arms_20261118/$arm/train/step_0200
    out=$REPO/outputs/fkl_dom_arms_20261118/$arm/checkpoint_logp
    if [ -f "$out/checkpoint_logp.npz" ]; then
      done_count=$((done_count + 1)); continue
    fi
    if [ -d "$ckpt" ] && [ -f "$ckpt/config.json" ]; then
      if pgrep -f "record_checkpoint_union_logp_cpu.py.*$arm" >/dev/null 2>&1; then
        continue
      fi
      echo "[$(date '+%F %T')] recording $arm" >> "$LOG"
      "$PY" -I "$REPO/scripts/analysis/record_checkpoint_union_logp_cpu.py" \
        --checkpoint "$ckpt" --positions-npz "$POS" --flag all \
        --out-dir "$out" --threads 10 >> "$LOG" 2>&1
      echo "[$(date '+%F %T')] $arm rc=$?" >> "$LOG"
    fi
  done
  if [ "$done_count" -eq "${#ARMS[@]}" ]; then
    echo "[$(date '+%F %T')] all arms recorded; watcher exit" >> "$LOG"
    exit 0
  fi
  sleep 60
done
echo "[$(date '+%F %T')] watcher timeout" >> "$LOG"
exit 4
