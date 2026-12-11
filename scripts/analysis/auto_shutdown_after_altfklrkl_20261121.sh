#!/bin/bash
# Wait for the alternating FKL/RKL pipeline to fully finish (training + eval +
# checkpoint logp + WEIGHTS_KEPT.txt), then shut the container down.
#
# Usage: auto_shutdown_after_altfklrkl_20261121.sh [runner_pid]
#
# Safety: if the pipeline hangs for >6h, do NOT shut down; leave the machine up
# so the failure can be inspected.  If the runner exits without the success
# marker, still shut down after a 3-minute grace period (execution has ended).
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
ROOT=$REPO/outputs/altfklrkl_t5_s5_T1p1_20261120
MARK=$ROOT/WEIGHTS_KEPT.txt
RESULT=$ROOT/result.json
LOGDIR=$REPO/outputs/logs/altfklrkl_t5_s5_T1p1_20261120
LOG=$LOGDIR/auto_shutdown.log
PID=${1:-}
mkdir -p "$LOGDIR"

echo "[$(date '+%F %T')] watcher start runner_pid=${PID:-auto}" >> "$LOG"

alive() {
  [ -n "${1:-}" ] || return 1
  local st
  st=$(ps -p "$1" -o stat= 2>/dev/null) || return 1
  [ -n "$st" ] && [ "${st#Z}" = "$st" ]
}

status=waiting
start=$(date +%s)
while true; do
  if [ -f "$MARK" ]; then status=marker_found; break; fi
  if [ -n "$PID" ]; then
    if ! alive "$PID"; then status=runner_exited_no_marker; break; fi
  else
    if ! pgrep -f "run_altfklrkl_20261120.sh" >/dev/null 2>&1; then
      status=runner_gone_no_marker; break
    fi
  fi
  if [ $(( $(date +%s) - start )) -gt 21600 ]; then
    status=timeout_6h; break
  fi
  sleep 60
done
echo "[$(date '+%F %T')] status=$status" >> "$LOG"

# The marker is the last thing the runner writes; allow a short race window.
if [ ! -f "$MARK" ] && [ "$status" != timeout_6h ]; then
  for _ in $(seq 1 36); do
    [ -f "$MARK" ] && { status="${status}_late_marker"; break; }
    sleep 5
  done
fi

if [ "$status" = timeout_6h ]; then
  echo "[$(date '+%F %T')] timeout: NOT shutting down" >> "$LOG"
  exit 4
fi

# Let the final npz/json writes reach disk.
sleep 30
sync
echo "[$(date '+%F %T')] result=$([ -f "$RESULT" ] && echo yes || echo no) marker=$([ -f "$MARK" ] && echo yes || echo no) -> shutdown" >> "$LOG"
/usr/bin/shutdown >> "$LOG" 2>&1
