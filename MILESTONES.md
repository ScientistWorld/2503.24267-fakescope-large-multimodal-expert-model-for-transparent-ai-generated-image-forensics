# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 19:21] - core_claim
- Validated the packaged scaled FakeScope reproduction with `python validate.py --compare`.
- The method implementation trains a frozen-vision, instruction-tuned multimodal model and uses token soft-scoring over `fake`/`real` to produce detection probabilities.
- Reproduced scaled core detection result: `fakescope_small` AP 100.0, AUC 100.0, accuracy 99.5833 on 240 balanced test images, versus `random_baseline` AP 56.2564 and accuracy 57.5.

### [2026-06-13 19:35] - secondary_claims
- Added the missing `scoring/EXPERIMENTS.md` deliverable.
- Added a scaled Table IX(iv) ablation comparing token softmax probabilities against hard argmax token decisions from the same FakeScope outputs.
- Reproduced the secondary soft-scoring effect: `fakescope_small` AP 100.0 versus `fakescope_small_argmax` AP 99.4189 on the scaled benchmark.

## Stop Justification
- Completed at milestone `secondary_claims`: the core detection claim and the token soft-scoring ablation claim are reproduced in the packaged scaled environment.
