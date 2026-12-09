#!/usr/bin/env bash
# 2026-12-05 logit 冲突探针全量重跑队列（TASKS.md P0→P1→P2 优先级）
# 用法: run_logit_conflict_full_20261205.sh <SPEC> [<SPEC> ...]
# 每个 spec 一个输出目录 outputs/logit_conflict_full_20261205/<SPEC>/，
# 完成写标记 QUEUE_DONE_<SPEC>；日志 outputs/logs/logit_conflict_full_20261205/<SPEC>.log

set -u
REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
ROOT=$REPO/outputs/logit_conflict_full_20261205
LOGDIR=$REPO/outputs/logs/logit_conflict_full_20261205
mkdir -p "$LOGDIR"

cd "$REPO"
for SPEC in "$@"; do
  MARK=$ROOT/QUEUE_DONE_$SPEC
  if [ -e "$MARK" ]; then
    echo "[skip] $SPEC already done"
    continue
  fi
  echo "[$(date '+%F %T')] start $SPEC"
  PYTHONPATH=src "$PY" -I scripts/analysis/probe_logit_conflict.py \
    --spec "$SPEC" --out-dir "$ROOT/$SPEC" \
    > "$LOGDIR/$SPEC.log" 2>&1
  RC=$?
  if [ $RC -eq 0 ]; then
    touch "$MARK"
    echo "[$(date '+%F %T')] done  $SPEC"
  else
    touch "$ROOT/QUEUE_FAIL_$SPEC"
    echo "[$(date '+%F %T')] FAIL  $SPEC rc=$RC (see $LOGDIR/$SPEC.log)"
  fi
done
echo "[$(date '+%F %T')] queue finished: $*"
