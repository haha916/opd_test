#!/bin/bash
# GPU idle auto-shutdown watchdog (user request, 2026-12-07).
# Shuts the machine down when EVERY GPU has been idle for IDLE_MINS
# consecutive minutes.  Idle = util < UTIL_TH% AND mem < MEM_TH MB on all
# GPUs (a busy or erroring nvidia-smi sample resets the idle timer --
# never counts toward shutdown).
# Safety valves:
#   DRY_RUN=1      log "would shut down" instead of calling shutdown
#   TEST_ALL_IDLE=1 treat every sample as idle (fast functional test)
#   IDLE_MINS/POLL idle minutes / poll seconds (defaults 20 / 60)
# Log: outputs/logs/gpu_idle_watch.log
set -u
IDLE_MINS=${IDLE_MINS:-20}
POLL=${POLL:-60}
UTIL_TH=${UTIL_TH:-5}
MEM_TH=${MEM_TH:-2000}
DRY_RUN=${DRY_RUN:-0}
TEST_ALL_IDLE=${TEST_ALL_IDLE:-0}
LOG=${LOG:-/root/autodl-tmp/OPSD_OnPolicyDistillation/outputs/logs/gpu_idle_watch.log}

mkdir -p "$(dirname "$LOG")"
note() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
note "watchdog started (idle>${IDLE_MINS}min poll=${POLL}s util_th=${UTIL_TH}% mem_th=${MEM_TH}MB dry_run=${DRY_RUN} test_all_idle=${TEST_ALL_IDLE})"

idle_secs=0
while :; do
  busy=0
  if [ "$TEST_ALL_IDLE" = "1" ]; then
    busy=0
  elif out=$(nvidia-smi --query-gpu=utilization.gpu,memory.used \
              --format=csv,noheader,nounits 2>/dev/null); then
    # idle only if EVERY gpu line is below both thresholds
    if echo "$out" | awk -F, -v u="$UTIL_TH" -v m="$MEM_TH" \
        '{ gsub(/ /,"",$1); gsub(/ /,"",$2);
           if ($1+0 >= u || $2+0 >= m) exit 1 }'; then
      busy=0
    else
      busy=1
    fi
  else
    busy=1   # nvidia-smi failed: never count toward shutdown
  fi

  if [ "$busy" -eq 1 ]; then
    if [ "$idle_secs" -ge 60 ]; then
      note "GPU busy again after ${idle_secs}s idle; timer reset"
    fi
    idle_secs=0
  else
    idle_secs=$((idle_secs + POLL))
    if [ $((idle_secs % 300)) -eq 0 ]; then
      note "GPU idle ${idle_secs}s / $((IDLE_MINS * 60))s"
    fi
  fi

  if [ "$idle_secs" -ge $((IDLE_MINS * 60)) ]; then
    note "GPU idle for ${IDLE_MINS}min -> shutdown"
    if [ "$DRY_RUN" = "1" ]; then
      note "DRY_RUN=1: would shut down now"
      exit 0
    fi
    sync
    /usr/bin/shutdown -h now || { note "shutdown command failed"; exit 5; }
    exit 0
  fi
  sleep "$POLL"
done
