#!/bin/bash
# FKL counterparts of three of today's RKL arms. Weights are kept.
#
#   fkl_full10           : H_S,H_T>=1.0, RKL1>0.2, 4,480
#   fkl_stu_high_tea_low : H_S>1, H_T<1, RKL1>0.2, 2,250
#   fkl_stu_low_tea_high : H_S<1, H_T>1, RKL1>0.2, 2,889
#
# fkl_full05 (broad_broad) is intentionally NOT trained.
#
# All arms: FKL at masked positions, 200 steps, lr=3e-6, seed=0.
# fkl_full10 is stored on /root/autodl-tmp; the two narrow arms are stored on
# the /root overlay because the data disk is tight.  Symlinks are created
# under outputs/ for the latter.
set -uo pipefail

REPO=/root/autodl-tmp/OPSD_OnPolicyDistillation
PY=/root/miniconda3/envs/verl_opd/bin/python
TRAIN=$REPO/scripts/analysis/train_fixed_pool_position_mask_loss.py
BASE=/root/autodl-tmp/models/models/Qwen3-1.7B
WAIT=$REPO/outputs/stu_low_tea_high_vs_base_20261127/QUEUE_DONE
ROOT=$REPO/outputs/fkl_arms_20261127
LOG=$REPO/outputs/logs/fkl_arms_20261127
mkdir -p "$ROOT/eval" "$LOG" /root/ckpts

F10_ROOT=$REPO/outputs/fkl_full10_lr3e6_20261127/train
SH_ROOT=/root/ckpts/fkl_stu_high_tea_low_lr3e6_20261127/train
SL_ROOT=/root/ckpts/fkl_stu_low_tea_high_lr3e6_20261127/train
mkdir -p "$F10_ROOT" "$SH_ROOT" "$SL_ROOT"

POS10=$REPO/outputs/highent1_20261127/positions.npz
POSSH=$REPO/outputs/stu_high_tea_low_20261127/positions.npz
POSSL=$REPO/outputs/stu_low_tea_high_20261127/positions.npz
POSALL=$REPO/outputs/shape_arms_20261116/positions.npz

echo "[$(date '+%F %T')] waiting for stu_low_tea_high RKL pipeline ($WAIT)"
start=$(date +%s)
while [ ! -f "$WAIT" ]; do
  now=$(date +%s)
  if [ $((now - start)) -gt 28800 ]; then
    echo "[$(date '+%F %T')] timeout waiting for current pipeline"; exit 4
  fi
  sleep 60
done
echo "[$(date '+%F %T')] current pipeline done; starting FKL arms"

if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  echo "[$(date '+%F %T')] no GPU"; exit 3
fi

check_space() {
  local mount=$1 need=$2
  local avail
  avail=$(df -BG "$mount" | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail:-0}" -lt "$need" ]; then
    echo "[$(date '+%F %T')] only ${avail}G free on $mount (need ${need}G)"
    return 1
  fi
  return 0
}

run_arm() {
  local name=$1 pos=$2 flag=$3 out=$4 mount=$5
  echo "[$(date '+%F %T')] TRAIN $name (FKL)"
  check_space "$mount" 4 || return 1
  "$PY" -I "$TRAIN" --positions-npz "$pos" --flag "$flag" --loss fkl \
    --steps 200 --lr 3e-6 --out-dir "$out" > "$LOG/${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] $name rc=$rc"
  if [ "$rc" -ne 0 ] || [ ! -f "$out/step_0200/model.safetensors" ]; then
    echo "[$(date '+%F %T')] $name FAILED"; tail -40 "$LOG/${name}.log"
    return 1
  fi
  echo "[$(date '+%F %T')] $name saved to $out/step_0200"
  return 0
}

run_arm fkl_full10 "$POS10" high_entropy_1p0 "$F10_ROOT" /root/autodl-tmp || exit 1
run_arm fkl_stu_high_tea_low "$POSSH" hs_gt1_ht_lt1_rkl02 "$SH_ROOT" /root || exit 1
run_arm fkl_stu_low_tea_high "$POSSL" hs_lt1_ht_gt1_rkl02 "$SL_ROOT" /root || exit 1

# Convenient symlinks for the two overlay checkpoints.
mkdir -p "$REPO/outputs/fkl_stu_high_tea_low_lr3e6_20261127"
mkdir -p "$REPO/outputs/fkl_stu_low_tea_high_lr3e6_20261127"
ln -sfn "$SH_ROOT" "$REPO/outputs/fkl_stu_high_tea_low_lr3e6_20261127/train"
ln -sfn "$SL_ROOT" "$REPO/outputs/fkl_stu_low_tea_high_lr3e6_20261127/train"

echo "[$(date '+%F %T')] all three FKL arms trained; start evaluation"

# base + three students + teacher; 4 students total, memory-safe.
"$PY" -I "$REPO/scripts/analysis/eval_pool_position_kl.py" \
  --positions-npz "$POSALL" \
  --models base="$BASE" fkl_full10="$F10_ROOT/step_0200" \
           fkl_stu_high_tea_low="$SH_ROOT/step_0200" \
           fkl_stu_low_tea_high="$SL_ROOT/step_0200" \
  --device cuda --max-response 7168 --segment 2048 --chunk 128 \
  --out "$ROOT/eval/pool_position_kl.npz" > "$LOG/eval_pool.log" 2>&1
echo "[$(date '+%F %T')] pool rc=$?"

"$PY" -I "$REPO/scripts/analysis/eval_holdout_kl.py" \
  --models base="$BASE" fkl_full10="$F10_ROOT/step_0200" \
           fkl_stu_high_tea_low="$SH_ROOT/step_0200" \
           fkl_stu_low_tea_high="$SL_ROOT/step_0200" \
  --device cuda --chunk 64 \
  --out "$ROOT/eval/holdout_repl64.json" > "$LOG/eval_repl64.log" 2>&1
echo "[$(date '+%F %T')] repl64 rc=$?"

"$PY" -I "$REPO/scripts/analysis/eval_teacher_eval_kl.py" \
  --models base="$BASE" fkl_full10="$F10_ROOT/step_0200" \
           fkl_stu_high_tea_low="$SH_ROOT/step_0200" \
           fkl_stu_low_tea_high="$SL_ROOT/step_0200" \
  --device cuda --max-response 16384 --chunk 64 \
  --out "$ROOT/eval/teacher_eval_kl.json" > "$LOG/eval_teacher.log" 2>&1
echo "[$(date '+%F %T')] teacher rc=$?"

"$PY" - <<'PY' > "$ROOT/training_summary.json"
import json
from pathlib import Path
repo = Path("/root/autodl-tmp/OPSD_OnPolicyDistillation")
arms = {
    "fkl_full10": repo / "outputs/fkl_full10_lr3e6_20261127/train/metrics.jsonl",
    "fkl_stu_high_tea_low": Path("/root/ckpts/fkl_stu_high_tea_low_lr3e6_20261127/train/metrics.jsonl"),
    "fkl_stu_low_tea_high": Path("/root/ckpts/fkl_stu_low_tea_high_lr3e6_20261127/train/metrics.jsonl"),
}
out = {}
for name, pp in arms.items():
    if not pp.exists():
        out[name] = {"missing": str(pp)}
        continue
    rows = [json.loads(l) for l in open(pp)]
    r0, r1 = rows[0], rows[-1]
    rec = {"step1": {"rkl": r0["mean_rkl_all"], "fkl": r0["mean_fkl_all"]},
           "last": {"rkl": r1["mean_rkl_all"], "fkl": r1["mean_fkl_all"]},
           "n_selected": r0["n_positions_selected"]}
    for k in ("rkl", "fkl"):
        n_all = r0["n_positions_all"]; frac = r0["n_positions_selected"] / n_all
        all0, all1 = r0[f"mean_{k}_all"], r1[f"mean_{k}_all"]
        s0, s1 = r0[f"mean_{k}_selected"], r1[f"mean_{k}_selected"]
        c0 = (all0 - frac * s0) / (1 - frac)
        c1 = (all1 - frac * s1) / (1 - frac)
        rec[k] = {"all_rel_drop": (all0 - all1) / all0,
                  "selected_rel_drop": (s0 - s1) / s0,
                  "complement_rel_drop": (c0 - c1) / c0}
    out[name] = rec
print(json.dumps(out, indent=2, ensure_ascii=False))
PY

touch "$ROOT/QUEUE_DONE"
echo "[$(date '+%F %T')] DONE; FKL weights kept at $F10_ROOT, $SH_ROOT, $SL_ROOT"
