# Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors, output paths, and hardcoded method handling.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` for split independence, method attachment, cross-slice leakage, and metric coverage.
- Checked that the evaluators read saved prediction artifacts from `scoring/predictions/*.jsonl` rather than regenerating the method inline.
- Grepped for cross-imports between `eval/train/` and `eval/test/`, paper-agreement metric names, and stale `scores_train` / `scores_test` references.
- Verified `bash -n` for both evaluation scripts.
- Verified `scoring/reference.json` parses with `python -m json.tool`; `jq` is not installed in this environment.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` files exist after editing.

## Changed

- Fixed the held-out test wrapper and evaluator so `eval/test/` no longer depends on `scoring/scores_train.json`; it now discovers methods directly from prediction artifacts like the train evaluator.
- Fixed auxiliary experiment method discovery. The first pass filtered `scaled_token_soft_scoring_ablation` to methods already listed in `reference.json`, which would have silently excluded future method variants. Both train and test now score every submitted prediction artifact in both scaled experiments.
- Added `worst_category_balanced_accuracy` to both split evaluators and `reference.json` to expose category-specific shortcuts that can hide behind global AP or accuracy.
- Added `brier_score` to both split evaluators and `reference.json` to make probability magnitudes matter alongside AP/AUC, reducing the value of rank-only or overconfident shortcut submissions.
- Added finite-value validation for `prob_fake` so NaN/Inf submissions fail instead of producing misleading metrics.
- Added missing `description` fields for all metric entries in `reference.json`.

## Runtime Concerns For Next Iteration

- The split is still only 120 examples per slice from 240 prediction rows. The new worst-category metric improves shortcut detection, but it may be noisy if some categories have few examples in a slice.
- Current saved `fakescope_small` predictions look close to saturated on global detection metrics. The runner should check whether `brier_score`, `calibration_error`, and `worst_category_balanced_accuracy` avoid all-100/all-0 saturation.
- The split assumes prediction rows include stable `image`, `label`, `prob_fake`, and preferably `category`. Missing `category` is handled as `unknown`, but a future method that drops categories weakens the subgroup metric.
- The top-level legacy `eval/evaluate.py` still exists and is not part of the train/test wrappers; this pass did not edit it because the allowed scope was the split evaluators and wrapper scripts.
