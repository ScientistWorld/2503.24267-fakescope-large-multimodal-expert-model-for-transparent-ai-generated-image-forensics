# Targets

Primary target: maximize AP on `scaled_fakeclass_detection` while preserving the prediction format consumed by `scripts/evaluate.sh`.

A valid submission writes one JSONL file per method under `scoring/predictions/`. Each row must include `label`, `prob_fake`, and `prediction`.

Secondary targets reward robust thresholded labels, class-balanced behavior, category-level consistency, and probability calibration. Improvements should stay within AI-generated image forensics and should preserve the reusable prediction interface so the same evaluator can score any method.
