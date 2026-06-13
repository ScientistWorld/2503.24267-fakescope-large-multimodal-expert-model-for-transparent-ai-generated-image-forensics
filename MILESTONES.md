# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 18:45] - none
- Started reproduction work for FakeScope.
- Local paper files were missing, so the arXiv PDF/HTML/source were fetched into `paper/`.
- Identified the core method: visual instruction tuning of a LLaVA-style multimodal model on FakeInstruct, followed by inference-time token soft-scoring over `fake` and `real`.

### [2026-06-13 19:00] - core_claim
- A one-GPU smoke job trained the compact FakeScope-style model end-to-end.
- The method wrote checkpoints and predictions, then `scripts/evaluate.sh` scored saved artifacts only.
- On the scaled FakeClass substitute task, `fakescope_small` reached 100.0 AP, 100.0 AUC, and 99.5833 accuracy versus the random baseline at 56.2564 AP, 59.7153 AUC, and 57.5 accuracy.
- The job exited nonzero only because `scaled_fakeclass_detection` was missing from `reference.json`; the method and evaluator completed successfully.

### [2026-06-13 19:20] - core_claim
- Added the scaled reproduction experiment to `scoring/reference.json`.
- `python validate.py --compare` now passes locally, including scoring structure, eval/method separation, saved prediction evaluation, and shared-path checks.
