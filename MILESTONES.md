# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 19:21] - core_claim
- Validated the packaged scaled FakeScope reproduction with `python validate.py --compare`.
- The method implementation trains a frozen-vision, instruction-tuned multimodal model and uses token soft-scoring over `fake`/`real` to produce detection probabilities.
- Reproduced scaled core detection result: `fakescope_small` AP 100.0, AUC 100.0, accuracy 99.5833 on 240 balanced test images, versus `random_baseline` AP 56.2564 and accuracy 57.5.

## Stop Justification
- Completed at milestone `core_claim`: the paper's core claim, multimodal forensic instruction tuning plus token soft-scoring supports accurate AI-image detection, is reproduced on the packaged scaled benchmark.
