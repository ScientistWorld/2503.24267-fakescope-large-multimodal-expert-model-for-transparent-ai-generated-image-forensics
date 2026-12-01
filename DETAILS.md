# Overview

FakeScope targets transparent AI-generated image forensics: it should classify an image as real or fake and provide query-contingent forensic reasoning. The paper's central claim is that multimodal forensic instruction tuning plus token-based probability estimation gives strong detection and interpretable analysis without adding a separate classifier head.

This workspace packages a scaled reproduction on real generator outputs (Tiny-GenImage, a public subset of GenImage). It instruction-tunes a pretrained LLaVA-1.5-architecture model (TinyLLaVA-1.4B) with the paper's recipe (frozen vision encoder, fully fine-tuned projector and language model), scores the fake probability from the `fake`/`real` token logits, and evaluates average precision and thresholded accuracy on fakes from the training generators, on fakes from generators never seen in training, and on all images pooled.

---

# Problem

The task is AI-generated image forensics: given an image, decide whether it is a real photograph or
the output of an image generator, and give a probability that it is generated, on a scale that holds for
generators never seen in training. A system
may also produce a natural-language response explaining its judgment.

## Data

All images come from the public Tiny-GenImage dataset (a balanced subset of GenImage). Real images
are ImageNet photographs. Generated images come from several image generators: pixel-space and
vector-quantized diffusion models, latent text-to-image diffusion models and a commercial service. `scripts/download.sh` fetches the source data
and builds three image sets under `data/genimage/`:

| Set | Path | Labels | Content |
|---|---|---|---|
| Training pool | `train.jsonl`, `train/` | yes (`label`, `generator`) | 5100 real photographs + 5098 fakes from three *training generators* (ADM, GLIDE, VQDM) |
| Dev slice | `dev.jsonl`, `dev/` | yes (`label`, `generator`, `slice`) | `seen`: 900 new fakes from the training generators + 900 photographs; `unseen`: 900 Midjourney fakes + 900 other photographs |
| Hidden test | `test.jsonl`, `test/` | no | 6000 images: 1500 new fakes from the training generators, 1500 fakes from two further generators that appear nowhere in `data/`, and 3000 photographs |

Image ids are random and carry no information. Every image, real or generated, went through the
same normalisation, so file format, size and compression carry no label information. Each image
was converted to RGB, centre-cropped to a square, resized to 224x224 (bicubic) and re-encoded as JPEG
at a random quality between 70 and 95. Grayscale photographs were removed.

The central difficulty is **generalisation to generators that were never seen in training**.
Detectors trained on a few generators tend to learn generator-specific traces that do not transfer.
The dev slice's `unseen` part (Midjourney) lets you measure this. The hidden test's unseen generators
are different ones, so a method tuned to Midjourney is not tuned to the test.

## Inputs and outputs

Input: an RGB image (and optionally a natural-language forensic question such as "What is the
authenticity of this image?").

Output, for every image in the dev slice and the hidden test:

- `prob_fake`: probability in [0, 1] that the image is generated;
- optionally `response`: a short natural-language answer or explanation (not scored).

The data code lives in `data/` and does not depend on `method/`.

---

# Method

FakeScope builds a multimodal forensic expert model by instruction-tuning a LLaVA-style vision-language model on FakeInstruct, a large instruction dataset derived from FakeChain forensic reasoning.

Paper method components:

- FakeChain: balanced real/fake image tuples with structured visual trace reasoning.
- ACoTI: a human-machine collection pipeline with steering categories, expert demonstrations, and few-shot chain-of-thought prompting of strong teacher models.
- FakeInstruct: about 2M visual instructions covering absolute authenticity, holistic reasoning, fine-grained trace evidence, and extended forensic discussion.
- FakeScope: a LLaVA-style architecture. The paper freezes the vision encoder and full-parameter fine-tunes the modality projector and language model.
- Token soft-scoring: at inference, prompt the model with a standardized authenticity question and normalize logits for anchor tokens such as `fake` and `real` with a softmax to obtain quantitative fake/real probabilities.

The reference implementation is `method/fakescope_lmm.py` (run by `scripts/method.sh`):

- Backbone: TinyLLaVA-1.4B (`bczhou/tiny-llava-v1-hf`), the LLaVA-1.5 architecture at small scale: CLIP ViT-L/14-336
  (576 patch tokens) -> 2-layer MLP projector -> TinyLlama-1.1B. The paper uses 7B LLaVA-v1.5 and mPLUG-Owl2.
- Instruction tuning on the training pool only, in the LLaVA-1.5 conversation template: per image the standard
  authenticity question ("What is the authenticity of this image?" -> "This image is fake/real."), a yes/no and a
  one-word variant, and one contextual turn on the image's provenance (generator family, or camera photograph).
  The paper's FakeInstruct (2M teacher-written reasoning instructions) is not available; this templated set is the
  scaled stand-in. `--instructions absolute` drops the contextual turn (paper Table VIII, "only absolute").
- Vision encoder frozen; projector and the whole language model fully fine-tuned (AdamW, lr 2e-5, cosine schedule
  with 3% warmup, no weight decay, bf16 autocast), batch 16, 2 epochs, no augmentation.
- Token soft-scoring at inference: softmax over the next-token logits of `fake` and `real` after
  "USER: <image>\nWhat is the authenticity of this image? ASSISTANT: This image is".

The reference row is the mean of three training seeds. Its ablations are the hard argmax decision instead of
soft-scoring (Table IX iv), training without the contextual turn (Table VIII), and the untuned LMM with the same
soft-scoring (zero-shot). Baselines: random scores and a UnivFD-style linear probe on frozen CLIP ViT-L/14 features.

---

# Evaluation

## What a method writes

One file per method, `scoring/predictions/<method>.jsonl`, with one JSON object per line and exactly
one row for every id in `data/genimage/dev.jsonl` and `data/genimage/test.jsonl`:

```json
{"id": "3f9c0a1b2c4d", "prob_fake": 0.87, "response": "This image is fake."}
```

Only `id` and `prob_fake` are read. Every other field (labels, categories, hard predictions,
thresholds, self-reported scores) is ignored. Hard decisions are made by the evaluator, at a threshold
it sets on the file's own dev rows (see below).

A file is scored as **failed**, with the worst value in every metric of every experiment, when:

- it cannot be parsed;
- a row for an evaluated id has a `prob_fake` that is not a finite number in [0, 1] (booleans count as invalid);
- an evaluated id appears twice;
- any evaluated id is missing.

A crash that leaves a partial file therefore costs the full penalty. Rows for other ids are ignored.

## Scripts

- `scripts/evaluate_train.sh` scores every prediction file on the labeled dev slice and writes
  `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` scores every prediction file on the hidden test and writes
  `scoring/scores_test.json`. Its answer key lives only in `eval/test/`.
- `scripts/evaluate.sh` runs both.

Neither script trains or runs a model. Both run with no arguments.

The reference rows (`fakescope_lmm`, its ablations and the baselines) are fixed by `eval/`: they are
always written, recomputed from recorded runs that `eval/` keeps. `fakescope_lmm` is the mean of three
training seeds. Their prediction files are not shipped; `scripts/method.sh` and `scripts/baseline.sh`
regenerate them. A prediction file identical to a recorded run is scored as that run's reference row,
and a file that reuses a reference name with different content is scored as `<name>__submitted`.

## Experiments and metrics

| Experiment | Weight | Images (test / dev) | Metrics (coefficient) |
|---|---|---|---|
| `genimage_seen_generators` | 0.3 | fakes from the training generators + photographs (3000 / 1800) | `ap` (1.0), `accuracy` (0.5) |
| `genimage_unseen_generators` | 0.5 | fakes from generators absent from the training pool + other photographs (3000 / 1800) | `ap` (1.0), `accuracy` (0.5) |
| `genimage_all_generators` | 0.2 | all images pooled (6000 / 3600) | `ap` (1.0) |

- `ap`: average precision of `prob_fake` for the fake class, in %. Tied scores are grouped, so row
  order cannot change it. On `genimage_all_generators` one ranking must put every fake, from any
  generator, above every photograph.
- `accuracy`: accuracy of the evaluator's own fake/real decision on the balanced slice, in %. The
  decision threshold is neither 0.5 nor anything the method writes: the evaluator takes the threshold
  with the best accuracy on the method's own `prob_fake` for the labeled dev slice and applies it
  unchanged to the hidden test (`scripts/evaluate_train.sh` does the same with two halves of the dev
  slice, each decided by the threshold that is best on the other half). A score scale that carries
  over from the dev slice's generators to the test's scores higher.

Only the order of the `prob_fake` values matters: no metric changes when a method rescales its
probabilities by any strictly increasing map (temperature, bias, re-centring). The dev rows are
therefore part of every test score: a file whose dev rows are missing or invalid fails on the test too.

The ranking adds, over experiments, the experiment weight times each metric's coefficient times its
improvement over the reference. Each improvement is taken in the metric's better direction and
normalised by how much that metric varies across ranked attempts.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 19:21] - core_claim
- Validated the packaged scaled FakeScope reproduction with `python validate.py --compare`.
- The method implementation trains a frozen-vision, instruction-tuned multimodal model and uses token soft-scoring over `fake`/`real` to produce detection probabilities.
- Reproduced scaled core detection result: `fakescope_small` AP 100.0, AUC 100.0, accuracy 99.5833 on 240 balanced test images, versus `random_baseline` AP 56.2564 and accuracy 57.5.

### [2026-06-13 19:35] - secondary_claims
- Added the missing `scoring/EXPERIMENTS.md` deliverable.
- Added a scaled Table IX(iv) ablation comparing token softmax probabilities against hard argmax token decisions from the same FakeScope outputs.
- Reproduced the secondary soft-scoring effect: `fakescope_small` AP 100.0 versus `fakescope_small_argmax` AP 99.4189 on the scaled benchmark.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 14m | **GPU**: 1.3h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 21m | **GPU**: 3.1h
- **Jobs**: 10 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
