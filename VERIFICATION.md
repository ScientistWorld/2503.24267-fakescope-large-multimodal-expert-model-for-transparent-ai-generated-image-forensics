# Verification Report

## Initial Assessment

The workspace started at `secondary_claims`. The core reproduction artifacts were present: paper briefing, method and baseline code, reusable data generation, artifact-based evaluation, reference and reproduced scores, train/test split evaluators, environment files, and completed job logs. The claimed milestone is justified for a scaled reproduction: the method runs end-to-end, beats a random baseline on the scaled binary forensic task, and includes a probability-versus-hard-decision ablation.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` leaked method internals in a file that must be method-agnostic for from-scratch scientists.
- Minor: `eval/evaluate.py` did not emit every metric with a nonzero coefficient in `scoring/reference.json`, even though train/test evaluators did.
- Minor: the two reproduced experiments had effective renormalized weights of 60%/40%, overweighting the auxiliary probability ablation relative to the core detection task.
- Cosmetic: the root worktree still contains pre-existing modified device placeholders (`README.md`, `manifest.json`) and deleted trajectory files. These were present before verification and are unrelated to the gym content.

## Fixes Applied

- Rewrote `scoring/EXPERIMENTS.md` to describe the dataset, prediction interface, and experiment purpose without architecture or training details.
- Extended `eval/evaluate.py` so `scripts/evaluate.sh` writes balanced accuracy, worst-category balanced accuracy, Brier score, and calibration error into `scoring/scores.json`.
- Regenerated `scoring/scores.json` from existing prediction artifacts.
- Adjusted reproduced-experiment weights in `scoring/reference.json` to make the effective scored ratio 80% core detection and 20% probability ablation while preserving total weight 1.0.
- Verified `scripts/download.sh` URLs: CIFAR-10 returns HTTP 200, and the HuggingFace CLIP model endpoint resolves successfully. Existing `data/downloads/` symlinks are paired with real fetches in `scripts/download.sh`.
- Ran `python validate.py --compare`; all checks pass.

## Final Judgment

The workspace is ready as a scaled research gym with clear limitations. Improve-mode agents can run the packaged method and evaluation directly. From-scratch agents can use the method-agnostic problem, evaluation, data, and experiment descriptions without needing the paper method. The main limitation is that the synthetic scaled task is close to saturated by the reproduced method, so future work should prioritize harder public benchmarks or richer synthetic traces before treating small improvements as strong scientific evidence.

- Milestone: secondary_claims
- Ready for gym use: partial
- Confidence: medium
- Key limitation: scaled synthetic data with near-saturated reproduced detection scores
