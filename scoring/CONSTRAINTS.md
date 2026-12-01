# Constraints

Hold fixed for a fair comparison:

- Fit model weights on the training pool (`data/genimage/train.jsonl`) only. The dev slice may be
  used for model selection, early stopping, thresholds and calibration, but not as training data.
- Do not use other images of generated or real content: no further GenImage, Tiny-GenImage or
  ImageNet images, and no detectors pretrained on AI-generated-image data. General-purpose
  pretrained models (vision encoders, language models, vision-language models) are allowed.
- Do not read `eval/test/` or anything derived from it, and do not try to identify hidden-test
  images by looking them up in public datasets.
- Keep the data normalisation of `data/prepare_genimage.py` and the image sets as built by
  `scripts/download.sh`.
- Score only with `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`. Do not compute or write
  scores inside method code.
- Output contract: one row per dev and test id with a finite `prob_fake` in [0, 1]; optional
  `response` text. Dev and test rows must come from the same model and procedure: the hidden test sets
  its decision threshold on the dev rows.

Allowed improvements include: better visual features or backbones, better instruction data or
training objectives, augmentation for robustness, ensembling, test-time augmentation, and
unsupervised use of the unlabeled test images. Rescaling probabilities (calibration) is allowed but
changes no metric.
