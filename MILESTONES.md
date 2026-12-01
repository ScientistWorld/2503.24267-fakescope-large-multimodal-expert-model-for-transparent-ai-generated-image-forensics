# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 18:57] - method_runs
- Implemented and ran the compact FakeScope-style pipeline: generated the scaled forensic dataset, trained the frozen-vision/projector/language-model instruction-tuned model, and wrote method predictions.
- Implemented the random baseline and artifact-based evaluator.

### [2026-06-13 18:59] - core_claim
- The compact FakeScope-style method beat the random baseline on the scaled FakeClass detection task.
- Reproduced result: `fakescope_small` AP 100.0, AUC 100.0, accuracy 99.5833 on 240 examples; `random_baseline` AP 56.2564, AUC 59.7153, accuracy 57.5.

### [2026-06-13 19:23] - core_claim_plus
- Added the scaled token soft-scoring ablation matching the paper's softmax-vs-argmax claim.
- `fakescope_small` AP 100.0 versus `fakescope_small_argmax` AP 99.4189 on the same saved predictions, showing that token probabilities retain more ranking information than hard decisions.
- `python validate.py --compare` passes with eval/method separation checks.

### [2026-06-13 19:35] - secondary_claims
- Audited the existing workspace and fixed the reproducibility mismatch between script defaults and the scored experiment.
- Job `6afd6700-3c8` reran `scripts/reproduce.sh` end-to-end with the documented defaults and passed `python validate.py --compare`.
- Restored `secondary_claims`: the scaled core detection result and token soft-scoring ablation are both produced by the packaged method/eval pipeline.

### [2026-06-13 20:05] - secondary_claims
- Rechecked the official FakeScope GitHub repository and confirmed it remains a placeholder with no released implementation, data, or checkpoints.
- Revalidated the packaged reproduction locally with `python validate.py --compare`; all checks passed.

### [2026-06-13 20:10] - secondary_claims
- Final verification passed after removing method-specific language from from-scratch-facing documentation and making the secondary probability-quality evaluator discover all submitted prediction files.
- Reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-12-01] - secondary_claims (hardening)
- Gym rebuilt on real generator outputs (Tiny-GenImage): training generators ADM/GLIDE/VQDM, Midjourney as the dev slice's unseen generator, SD1.5 + Wukong held out for the hidden test (6000 images, answer key only in `eval/test/`).
- Reference restored toward the paper: TinyLLaVA-1.4B (LLaVA-1.5 architecture), frozen vision encoder, projector + LLM fully fine-tuned, LLaVA-1.5 template, token soft-scoring. Reference row = mean of 3 seeds (job d82ee59c-3ad).
- Hidden test: seen generators AP 99.74 / acc 96.99, unseen generators AP 76.42 / acc 60.37, all images AP 90.75; CLIP linear probe 98.40 / 68.29 / 86.94; argmax ablation unseen AP 57.06; zero-shot LMM unseen AP 48.91.
- Metrics now depend only on the order of prob_fake (AP; accuracy at the evaluator's dev-set threshold; pooled AP); Brier dropped. See HARDENING.md.

## Stop Justification
- Completed at milestone `secondary_claims`.
