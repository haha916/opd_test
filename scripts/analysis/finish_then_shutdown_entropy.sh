#!/bin/bash
# Wait for the 200-step dynamic-entropy wrapper (PID 19168) to exit, then
# power off only if both arm evals completed successfully.
set -u

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
R=$REPO/outputs/entropy_arms_200_20261114
TASK_OUT=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/2b725a31-13dd-43de-a303-b6b5ded7462a/tasks/b5mtlj033.output
WRAPPER_PID=19168

echo "[$(date +%F' '%H:%M:%S)] watchdog started; waiting for PID $WRAPPER_PID"
while kill -0 "$WRAPPER_PID" 2>/dev/null; do
  sleep 30
done
sleep 10

if [ -f "$R/eval/entropy_dyn/all_summary.json" ] \
   && [ -f "$R/eval/entropy_gt/all_summary.json" ] \
   && grep -q "ALL DONE" "$TASK_OUT" 2>/dev/null; then
  echo "[$(date +%F' '%H:%M:%S)] entropy arms finished OK; shutting down"
  sync
  /usr/bin/shutdown -h now
else
  echo "[$(date +%F' '%H:%M:%S)] wrapper exited but checks failed; NOT shutting down"
  ls -la "$R/eval/entropy_dyn" "$R/eval/entropy_gt" 2>/dev/null
  tail -20 "$TASK_OUT" 2>/dev/null
fi
