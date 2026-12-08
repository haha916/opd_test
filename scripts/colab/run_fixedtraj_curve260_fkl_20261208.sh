#!/bin/bash
# Fixed-trajectory 260-step FKL arm: same protocol as the RKL 400-step run
# (fixedtraj_curve400_20261207, currently running on another VM) with the
# arm swapped to FKL and the horizon shortened to 260 steps.
#
#   same pool multiquery_fixed_20261109, --all-positions, lr 3e-6,
#   batch 64, seed 0, 1.7B <- 4B-Instruct, same eval protocol
#   (aime24/25/amc23, n=4, 32k, T=1.0 / top_p 1.0 / top_k -1, non-thinking)
#   => the FKL curve is point-by-point comparable with the RKL curve.
#
# No snapshots before step 100; snapshots at 100,120,...,240 + final 260
# -> eval points = base + step_100..step_260 every 20 (10 total).
# Results push back to opd_test per evaluated point under
# colab_results/fixedtraj_curve260_fkl_20261208/ (same mechanism as the
# RKL run).  All heavy work is delegated to run_fixedtraj_curve400_20261207.sh.
#
# Usage:
#   PYTHON=/content/verl_env/bin/python bash scripts/colab/run_fixedtraj_curve260_fkl_20261208.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK=${TASK:-fixedtraj_curve260_fkl_20261208}
export ARMS=${ARMS:-fkl}
export STEPS=${STEPS:-260}
export SAVE_STEPS=${SAVE_STEPS:-"100,120,140,160,180,200,220,240"}

exec bash "${HERE}/run_fixedtraj_curve400_20261207.sh" "$@"
