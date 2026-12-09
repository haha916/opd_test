#!/bin/bash
# fkl recovery v3 (2026-12-07, after ENOSPC at the final save of v2.1).
# Salvage: fkl step_0300/0400/0500 are complete; only cum600 is missing.
# Plan: eval+delete 300 and 400 -> continuation run (init=step_0500,
# 100 steps, fresh Adam; documented caveat) -> mv its ckpt into
# train_ext/run1/step_0600 (gate/probe expect that path) -> eval 500
# (delete weights) -> eval 600 (keep weights).  Then QUEUE_DONE_EXT and
# the shutdown watcher chain (dynamics/probes/compare/gate) takes over.
set -uo pipefail
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
TEACHER=/root/autodl-tmp/models/models/Qwen3-4B-Instruct-2507
TASK=$REPO/tasks/zeroconf_20261206
ROOT=$REPO/outputs/zeroconf_20261206
LOG=$REPO/outputs/logs/zeroconf_20261206
DATA=$REPO/outputs/multiquery_fixed_20261109/teacher_logp.jsonl
SEL_TRAIN=$TASK/selected_64.json
SEL_HOLD=$TASK/selected_repl_64.json
POOL_POS=$TASK/pool_positions.npz
EVAL_POOL=$REPO/scripts/analysis/eval_pool_position_kl.py
EVAL_HP=$REPO/scripts/analysis/eval_holdout_position_kl.py
EVAL_TP=$REPO/scripts/analysis/eval_teacher_position_kl.py
MANIFEST=$LOG/deleted_weights_manifest_ext_20261206.txt
ARM=zeroconf_fkl
RUN=$ROOT/$ARM/train_ext/run1

mkdir -p "$LOG"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/ext_queue.log"; }
disk() { log "disk: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4" free"}')"; }
rm -f "$ROOT/QUEUE_FAIL_EXT" "$ROOT/QUEUE_DONE_EXT"

# 0) sanity: the three salvaged ckpts must be complete
for c in 300 400 500; do
  [ -s "$RUN/step_0$c/model.safetensors" ] || { log "MISSING $RUN/step_0$c/model.safetensors"; touch "$ROOT/QUEUE_FAIL_EXT"; exit 4; }
done
rm -rf "$RUN/step_0600"   # 8KB partial from the ENOSPC crash
disk

eval_ckpt() {  # cum ckpt
  local cum=$1 ckpt=$2
  for kind in pool holdout_pos teacher_pos; do
    case $kind in
      pool) out=$ROOT/eval/ext/pool_${ARM}_s${cum}.npz; cmd=("$PY" -I "$EVAL_POOL" --data "$DATA" --selected "$SEL_TRAIN" --positions-npz "$POOL_POS" --models "base=$BASE" "$ARM=$ckpt" --teacher-path "$TEACHER" --device cuda --max-response 7168 --segment 2048 --chunk 128 --out "$out");;
      holdout_pos) out=$ROOT/eval/ext/holdout_pos_${ARM}_s${cum}.npz; cmd=("$PY" -I "$EVAL_HP" --data "$DATA" --selected "$SEL_HOLD" --models "base=$BASE" "$ARM=$ckpt" --teacher-path "$TEACHER" --device cuda --chunk 128 --out "$out");;
      teacher_pos) out=$ROOT/eval/ext/teacher_pos_${ARM}_s${cum}.npz; cmd=("$PY" -I "$EVAL_TP" --models "base=$BASE" "$ARM=$ckpt" --teacher-path "$TEACHER" --device cuda --max-response 16384 --out "$out");;
    esac
    if [ -s "$out" ]; then log "SKIP $kind s$cum (exists)"; continue; fi
    log "EVAL $kind s$cum"
    "${cmd[@]}" > "$LOG/${kind}_${ARM}_s${cum}.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ] || [ ! -s "$out" ]; then
      log "EVAL FAILED $kind s$cum rc=$rc"; tail -30 "$LOG/${kind}_${ARM}_s${cum}.log"
      touch "$ROOT/QUEUE_FAIL_EXT"; exit 6
    fi
  done
}

del_weights() {  # ckpt
  if [ -f "$1/model.safetensors" ]; then
    ls -la "$1/model.safetensors" >> "$MANIFEST"
    rm "$1/model.safetensors" && echo "deleted: $1/model.safetensors (eval done)" >> "$MANIFEST"
  fi
}

# 1) eval+delete 300, 400 (frees ~6.4G before the continuation run)
for c in 300 400; do
  eval_ckpt "$c" "$RUN/step_0$c"
  del_weights "$RUN/step_0$c"
done
disk

# 2) continuation: 100 steps from step_0500 -> the missing cum600
cont=$ROOT/$ARM/train_ext/run1b
if [ ! -f "$cont/step_0100/model.safetensors" ]; then
  log "TRAIN fkl continuation 100 steps init=$RUN/step_0500"
  "$PY" -I "$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py" \
    --data "$DATA" --selected "$SEL_TRAIN" \
    --positions-npz "$TASK/positions.npz" --flag zeroconf_760 \
    --loss fkl --model-path "$RUN/step_0500" --teacher-path "$TEACHER" \
    --steps 100 --lr 3e-6 --batch-size 64 --seed 0 \
    --out-dir "$cont" > "$LOG/${ARM}_ext_cont.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && [ -f "$cont/step_0100/model.safetensors" ] || { log "CONT TRAIN FAILED rc=$rc"; tail -30 "$LOG/${ARM}_ext_cont.log"; touch "$ROOT/QUEUE_FAIL_EXT"; exit 5; }
fi
disk

# 3) move (rename, zero-copy) the continued ckpt into the canonical final
#    path, THEN eval 500/600
mkdir -p "$RUN/step_0600"
mv "$cont/step_0100/"* "$RUN/step_0600/" || { log "mv final files failed"; touch "$ROOT/QUEUE_FAIL_EXT"; exit 7; }
[ -s "$RUN/step_0600/model.safetensors" ] || { log "mv verify failed"; touch "$ROOT/QUEUE_FAIL_EXT"; exit 7; }
rm -rf "$cont"
log "fkl final (continued from s500) in place at $RUN/step_0600"
disk

eval_ckpt 500 "$RUN/step_0500"
del_weights "$RUN/step_0500"
eval_ckpt 600 "$RUN/step_0600"
rm -rf "$cont"   # keep only the canonical final copy
disk

touch "$ROOT/QUEUE_DONE_EXT"
log "ALL DONE: $ROOT/QUEUE_DONE_EXT (fkl final = s500+100-step continuation)"
