# Blind effective-path review

Each line of `blind_cases.jsonl` is one full completion.  The companion
`blind_key.json` must not be opened until all cases are annotated.  Cases come
from two groups (correct/wrong hard outputs, or gain/lose entry branches); the
group is hidden.

For each case, answer three binary questions about the **first complete
mathematical step** after the opening of the completion:

1. `first_step_valid` — Is the step mathematically valid?  A step means a
   self-contained derivation, substitution, equation setup, or computation
   (not a restatement of the problem).  Use `null` if there is no complete
   step or it is impossible to judge.
2. `new_subgoal_or_fix` — Does the step introduce a new subgoal, a new
   representation, or correct an earlier error?  (yes/no)
3. `step_used_later` — Is the result of that step actually used in the
   subsequent reasoning?  (yes/no)

Fill `blind_annotations_template.jsonl` and keep `case_id` unchanged.  Do not
consult the model name, the branch, or the final-answer correctness while
annotating.

After annotation, join with the key.  Use `--positive-group` /
`--negative-group` matching the hidden groups: hard = `correct`/`wrong`;
recovery branches = `gain`/`lose`; v1 counterfactual branches = run the
scorer twice, `forced` vs `natural` and `suppressed` vs `natural`, where
v1 `natural` = natural samples that picked v* (target_first=1) and
`suppressed` = natural samples that did not (target_first=0).

```bash
python -I scripts/analysis/score_blind_review.py \
  --annotations .../blind_annotations.jsonl \
  --key .../blind_key.json \
  --positive-group gain --negative-group lose \
  --out-dir ...
```
