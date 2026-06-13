# Verification Report

## Initial Assessment

The workspace started at `secondary_claims`. The claimed milestone is justified for a scaled reproduction: the packaged method trains and predicts end-to-end, the evaluator reads saved prediction artifacts rather than rerunning the method, the reproduced method beats the random baseline on the scaled binary forensic task, and a secondary probability-quality experiment is present.

`python validate.py --compare` passed before and after verification edits. The official project repository was previously checked and remains a placeholder, so the scaled substitute environment is still the usable gym artifact.

## Issues Found

- Minor: method-specific language appeared in from-scratch-facing documents, especially `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `briefing/evaluation.md`.
- Minor: the secondary scored experiment name and descriptions exposed the reproduced method's probability-estimation implementation detail rather than describing the scientific quantity being measured.
- Minor: `eval/evaluate.py` hardcoded the secondary experiment to two reproduced method names, so a future method's prediction file would not be scored there.
- Minor: scaled reference rows used compact reproduction method names for mapped paper values without an explicit note explaining that the paper did not report those compact-setting results.
- Cosmetic: generated Python cache directories and unused `tmp/` inspection clones were present.
- Residual limitation: the scaled synthetic task is close to saturated by the reproduced method, although the random baseline remains far below it.

## Fixes Applied

- Rewrote the method-safe documentation to describe the problem, output contract, constraints, and direction without leaking architecture, training recipe, or implementation details.
- Renamed the secondary scored experiment to `scaled_probability_quality_ablation` and regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Updated `eval/evaluate.py`, `eval/train/evaluate.py`, and `eval/test/evaluate.py` descriptions to be method-agnostic.
- Changed `eval/evaluate.py` so the secondary experiment scores every prediction file discovered under `scoring/predictions/`, matching the reusable behavior of the train/test evaluators.
- Added `notes` fields to the scaled reference experiments explaining that mapped compact-method rows are comparison anchors, not paper-reported compact-setting results.
- Removed generated Python cache directories and unused `tmp/` clones.
- Verified `scripts/download.sh` URLs: CIFAR-10 returned HTTP 200, and the HuggingFace model endpoint redirected to HTTP 200. No committed `shared/` references were found in `method/`, `eval/`, `baseline/`, `scripts/`, or `data/`.
- Reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready as a scaled research gym with clear limitations. Improve-mode agents can run the packaged method and evaluate new prediction artifacts. From-scratch agents can use the problem, data, evaluation scripts, and method-safe scoring guidance without being handed the paper's implementation details.

- Milestone: secondary_claims
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled synthetic data with near-saturated reproduced detection scores
