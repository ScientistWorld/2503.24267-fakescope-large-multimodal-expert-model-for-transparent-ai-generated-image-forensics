# Targets

Primary target: maximize AP on `scaled_fakeclass_detection` while preserving the prediction format consumed by `scripts/evaluate.sh`.

A valid submission writes one JSONL file per method under `scoring/predictions/`. Each row must include `label`, `prob_fake`, and `prediction`.

Paper reference targets are recorded in `scoring/reference.json` for FakeBench qualitative detection, FakeBench quantitative token soft-scoring, and transparent forensic capability. The scaled reproduction is not expected to match those absolute numbers, but improvements should be interpreted against the same research goal: better AI-generated image forensics from multimodal instruction tuning and token-probability scoring.
