#!/bin/bash
# Wait for the queued static-RKL + selective dynamic-FKL run (PID 24190) to
# finish, then power off only if the run completed successfully.
#
# The run is the last item in the queue: it starts only after the large-KL
# hard-exclude arm has finished training and evaluation.
set -u

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
RUNNER_PID=24190
HARD_EVAL=$REPO/outputs/kl_hard_largekl_20261115/eval/all_but_hard_largekl_ge03/all_summary.json
LOG=$REPO/outputs/logs/long_run_20261115/train_static_rkl_dynamic_fkl.log
TASK_OUT=/tmp/claude-0/-root-autodl-tmp-OPSD-OnPolicyDistillation/e74782a9-755d-4425-8850-d009c2163be1/tasks/bk7wlf19p.output
WATCH_LOG=$REPO/outputs/logs/shutdown_watch_20261115.log

echo "[$(date +%F' '%H:%M:%S)] watchdog started; waiting for PID $RUNNER_PID" >> "$WATCH_LOG"
start=$(date +%s)
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - start)) -gt 50400 ]; then
    echo "[$(date +%F' '%H:%M:%S)] watchdog timeout after 14h; NOT shutting down" >> "$WATCH_LOG"
    exit 2
  fi
  sleep 30
done
sleep 20

if [ -f "$HARD_EVAL" ] \
   && [ -f "$LOG" ] \
   && grep -q "done; mode=dynamic_fkl" "$LOG"; then
  echo "[$(date +%F' '%H:%M:%S)] final run finished OK; shutting down" >> "$WATCH_LOG"
  tail -5 "$LOG" >> "$WATCH_LOG"
  sync
  /usr/bin/shutdown -h now
else
  echo "[$(date +%F' '%H:%M:%S)] runner exited but checks failed; NOT shutting down" >> "$WATCH_LOG"
  ls -la "$HARD_EVAL" "$LOG" 2>/dev/null >> "$WATCH_LOG"
  tail -30 "$LOG" >> "$WATCH_LOG" 2>/dev/null
  tail -30 "$TASK_OUT" >> "$WATCH_LOG" 2>/dev/null
fi
