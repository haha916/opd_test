#!/bin/bash
# Pack the small data files needed by the trajectory-refresh Colab run.
#
# Usage:
#   bash scripts/colab/pack_branch_refresh_data.sh [output.tar.gz]
# Then upload the tar to MyDrive/outputs/ and untar into the Colab repo:
#   tar xzf branch_refresh_data_20261201.tar.gz -C /content/OPSD_OnPolicyDistillation
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:-/root/autodl-tmp/branch_refresh_data_20261201.tar.gz}
cd "$REPO"
tar czf "$OUT" \
  outputs/multiquery_fixed_20261109/teacher_logp.jsonl \
  outputs/multiquery_fixed_20261109/state_diversity/selected_64.json \
  outputs/teacher_state_traj_20261109/prompts.pkl \
  outputs/diverse_queries_20261109.json
ls -lh "$OUT"
