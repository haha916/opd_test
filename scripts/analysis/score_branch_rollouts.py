#!/usr/bin/env python
"""Score free-generation rollouts on held-out questions.

Rows must contain ``text`` and ``ground_truth`` (the rollout generators write
both).  The reward is the project's boxed-answer checker
(``src/rewards/math_reward.py``), matching ``scripts/eval/eval_ckpt_bench.py``.

Reports sample-level accuracy, per-question accuracy, pass@k, and a boxed-answer
majority vote (ties count as wrong).

Example:
  python -I scripts/analysis/score_branch_rollouts.py \
    --rollouts work/accuracy/A_final.jsonl --out work/accuracy/A_final.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rewards.math_reward import (  # noqa: E402
    compute_score,
    last_boxed_only_string,
    remove_boxed,
    strip_string,
)


def norm_answer(text):
    s = last_boxed_only_string(text)
    if s is None:
        return None
    try:
        return strip_string(remove_boxed(s))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-key", default="query")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.rollouts)]
    groups = defaultdict(list)
    n = correct = boxed = 0
    for i, r in enumerate(rows):
        text = r.get("text", "")
        gt = r.get("ground_truth", "")
        c = 0
        has_box = last_boxed_only_string(text) is not None
        try:
            c = int(compute_score(solution_str=text, ground_truth=gt) > 0)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] scoring failed for row {i}: {exc}")
        if c:
            correct += 1
        if has_box:
            boxed += 1
        n += 1
        key = r.get(args.group_key, r.get("prompt_index", i))
        groups[key].append({"correct": c, "answer": norm_answer(text)})

    per_q = {}
    for key, items in groups.items():
        k = len(items)
        per_q[str(key)] = {
            "n": k,
            "acc": sum(x["correct"] for x in items) / max(k, 1),
            "pass_at_k": int(any(x["correct"] for x in items)),
            "majority_correct": None,
        }
        # Majority vote: no strict majority among boxed answers (or no boxed
        # answer at all) counts as wrong, so every question stays in the
        # denominator and majority_acc values are comparable across tags.
        per_q[str(key)]["majority_correct"] = 0
        answers = [x["answer"] for x in items if x["answer"] is not None]
        if answers:
            top, cnt = Counter(answers).most_common(1)[0]
            if cnt * 2 > len(answers):
                # Check the majority answer directly against ground truth via
                # the paired sample's ground_truth.
                gt = None
                for r in rows:
                    if str(r.get(args.group_key, r.get("prompt_index"))) == str(key):
                        gt = r.get("ground_truth")
                        break
                if gt is not None:
                    per_q[str(key)]["majority_correct"] = int(
                        compute_score(solution_str=f"\\boxed{{{top}}}",
                                      ground_truth=gt) > 0)

    maj_vals = [v["majority_correct"] for v in per_q.values()]
    out = {
        "rollouts": args.rollouts,
        "n_samples": n,
        "n_questions": len(per_q),
        "sample_acc": correct / max(n, 1),
        "boxed_rate": boxed / max(n, 1),
        "question_acc_mean": (sum(v["acc"] for v in per_q.values())
                              / max(len(per_q), 1)),
        "pass_at_k": (sum(v["pass_at_k"] for v in per_q.values())
                      / max(len(per_q), 1)),
        "majority_acc": (sum(maj_vals) / len(maj_vals)) if maj_vals else None,
        "per_question": per_q,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"},
                     indent=2, ensure_ascii=False))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
