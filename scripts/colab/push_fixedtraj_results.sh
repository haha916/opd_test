#!/bin/bash
# Push fixedtraj_curve results from the Colab VM back to opd_test.
#
# Copies the small artifacts (per-checkpoint summaries, curve.csv/json,
# metrics, config, logs) into colab_results/fixedtraj_curve_20261206/
# inside the repo clone, commits and pushes to main.  The per-sample
# generation dumps (<bench>.jsonl, tens of MB per checkpoint) are NOT
# pushed -- only summaries and log tails.
#
# Requires GITHUB_TOKEN in the environment (Colab secret or getpass
# cell).  Safe to re-run at any time: only new/changed files are
# committed; if main moved ahead, it pulls --ff-only and retries once.
#
# Usage:  GITHUB_TOKEN is read from the environment:
#   bash scripts/colab/push_fixedtraj_results.sh
set -uo pipefail

REPO=${REPO:-/content/OPSD_OnPolicyDistillation}
RESULT_DIR=${RESULT_DIR:-/content/outputs/fixedtraj_curve_20261206}
STAMP=20261206
DEST_REL="colab_results/fixedtraj_curve_${STAMP}"
BRANCH=${BRANCH:-main}
PYTHON=${PYTHON:-/content/verl_env/bin/python}

if [ -z "${GITHUB_TOKEN:-}" ]; then
    echo "[push] GITHUB_TOKEN not set -- skip (results stay on VM disk only)"
    exit 0
fi
if [ ! -d "${REPO}/.git" ]; then
    echo "[push] ERROR: ${REPO} is not a git repo"; exit 1
fi
if [ ! -d "$RESULT_DIR/eval" ]; then
    echo "[push] nothing to push yet (${RESULT_DIR}/eval missing)"; exit 0
fi

DST="${REPO}/${DEST_REL}"
mkdir -p "$DST"

# --- copy small artifacts, preserving relative paths -----------------------
cd "$RESULT_DIR" || exit 1
find eval -type f \( -name 'all_summary.json' -o -name '*_summary.json' \
    -o -name 'curve.csv' -o -name 'curve.json' -o -name 'metrics.jsonl' \
    -o -name 'train_config.json' \) -print0 | \
    tar cf - --null -T - | (cd "$DST" && tar xf -)

mkdir -p "$DST/logs"
# eval/run logs: keep only the tail (vLLM progress lines are huge, errors at end)
for f in logs/*_eval.log logs/run_*.log; do
    [ -f "$f" ] || continue
    tail -300 "$f" > "$DST/$f"
done
# training / curve logs are small -- full copy
for f in logs/*_train.log logs/*_curve.log; do
    [ -f "$f" ] && cp "$f" "$DST/$f"
done

cd "$REPO" || exit 1
git config user.name  "${GIT_AUTHOR_NAME:-haha916}"
git config user.email "${GIT_AUTHOR_EMAIL:-haha916@users.noreply.github.com}"
git add "$DEST_REL"
if git diff --cached --quiet; then
    echo "[push] no new results to commit"
    exit 0
fi

SUMMARY=$("$PYTHON" - <<'PY' 2>/dev/null || true
import pathlib

root = pathlib.Path("colab_results/fixedtraj_curve_20261206/eval")
parts = []
if root.is_dir():
    for arm_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tags = sorted(q.parent.name for q in arm_dir.glob("*/all_summary.json"))
        if tags:
            parts.append(f"{arm_dir.name}: {tags[0]}..{tags[-1]} ({len(tags)} pts)")
print("; ".join(parts) or "no points yet")
PY
)
git commit -m "Results: fixedtraj_curve_${STAMP} $(date '+%F %T') -- ${SUMMARY:-partial}

Co-Authored-By: Claude Code <noreply@anthropic.com>"

# --- push (token via env; never echoed) ------------------------------------
CRED='!f(){ printf "username=x-access-token\npassword=%s\n" "$GITHUB_TOKEN"; }; f'
GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c "credential.helper=$CRED" \
    push origin "HEAD:$BRANCH" && { echo "[push] OK -> ${DEST_REL}"; exit 0; }

echo "[push] rejected -- pulling and retrying once"
GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c "credential.helper=$CRED" \
    pull --ff-only origin "$BRANCH" || { echo "[push] pull failed; re-run later"; exit 2; }
GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c "credential.helper=$CRED" \
    push origin "HEAD:$BRANCH" && echo "[push] OK (after pull)" \
    || { echo "[push] FAILED after retry; re-run this script later"; exit 3; }
