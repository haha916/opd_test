#!/bin/bash
# Shut the instance down after the current training plan finishes.
#
# Waits for:
#   1) outputs/both_low_ent_vs_base_20261127/QUEUE_DONE
#      (the last training+eval pipeline: both-low-entropy RKL+FKL)
#   2) outputs/heldout_positions/teacher_stu_low_rkl_sample150.summary.json
#      (the teacher-generated per-position analysis)
#
# The both-low queue itself waits for the three FKL arms, so its marker
# implies all training queues are done.
#
# Safety: if the last queue dies without its marker, shut down after a short
# grace period; if something hangs, an 8h deadline still shuts the machine
# down so it does not stay idle/billing.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
BOTH=$REPO/outputs/both_low_ent_vs_base_20261127/QUEUE_DONE
TEACH=$REPO/outputs/heldout_positions/teacher_stu_low_rkl_sample150.summary.json
LOG=$REPO/outputs/logs/auto_shutdown_after_fkl_bothlow_20261127.log
mkdir -p "$(dirname "$LOG")"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

BOTH_PID=$(pgrep -f 'run_both_low_ent_20261127.sh' | head -1)
TEACH_PID=$(pgrep -f 'eval_teacher_position_kl.py' | head -1)
log "watcher start both_pid=${BOTH_PID:-none} teach_pid=${TEACH_PID:-none}"
deadline=$(( $(date +%s) + 8*3600 ))
both_failed=0
teach_failed=0

while true; do
  both_ok=0; teach_ok=0
  [ -f "$BOTH" ] && both_ok=1
  [ -f "$TEACH" ] && teach_ok=1
  if [ "$both_ok" -eq 1 ] && { [ "$teach_ok" -eq 1 ] || [ "$teach_failed" -eq 1 ]; }; then
    log "last training queue done; teacher marker=$teach_ok failed=$teach_failed"
    break
  fi
  if [ "$both_ok" -eq 0 ] && [ -n "$BOTH_PID" ] \
     && ! kill -0 "$BOTH_PID" 2>/dev/null; then
    log "both-low runner exited without QUEUE_DONE"
    both_failed=1
    break
  fi
  if [ "$teach_ok" -eq 0 ] && [ "$teach_failed" -eq 0 ] \
     && [ -n "$TEACH_PID" ] && ! kill -0 "$TEACH_PID" 2>/dev/null; then
    log "teacher eval exited without summary; marking teacher failed"
    teach_failed=1
  fi
  if [ "$(date +%s)" -gt "$deadline" ]; then
    log "8h deadline reached; shutting down"
    break
  fi
  sleep 60
done

# If the training queue failed but the teacher eval is still running, give it
# up to 10 minutes to finish before shutdown.
if [ "$both_failed" -eq 1 ] && [ "$teach_failed" -eq 0 ] \
   && [ -n "$TEACH_PID" ] && kill -0 "$TEACH_PID" 2>/dev/null; then
  log "waiting up to 10min for teacher eval after training failure"
  for _ in $(seq 1 20); do
    [ -f "$TEACH" ] && break
    kill -0 "$TEACH_PID" 2>/dev/null || break
    sleep 30
  done
fi

{
  log "final status:"
  log "  both_done=$([ -f "$BOTH" ] && echo yes || echo no)"
  log "  teacher_done=$([ -f "$TEACH" ] && echo yes || echo no)"
  tail -20 "$REPO/outputs/logs/both_low_ent_20261127/rkl_train.log" 2>/dev/null || true
  tail -20 "$REPO/outputs/logs/both_low_ent_20261127/fkl_train.log" 2>/dev/null || true
  ls -lh "$REPO/outputs/both_low_ent_vs_base_20261127" 2>/dev/null || true
} >> "$LOG" 2>&1

sleep 30
sync
log "calling /usr/bin/shutdown"
/usr/bin/shutdown >> "$LOG" 2>&1 || true
sleep 30
log "shutdown returned; trying poweroff"
/usr/sbin/poweroff >> "$LOG" 2>&1 || true
