# Hardening: FakeScope gym (arXiv 2503.24267)

**Do better results now score higher? Yes.**

- A genuinely better variant beats the reference on every seed. With blur and JPEG augmentation added to
  the reference recipe, each of three seeds scores above the best reference seed. Every bootstrap
  interval excludes zero.
- Every weaker variant and every brute force scores lower.
- All shortcuts listed in `REDTEAM.md` are closed.
- So are the two hand-written rules found while hardening: rescaling the reference's probabilities, and
  averaging the reference's shipped runs.
- Two shortcuts remain open: training on the labeled dev slice, and looking test images up in the
  public source dataset. Both break `scoring/CONSTRAINTS.md`, and the grader has to catch them (§4).

The red-team report found three problems with the gym before this iteration:

- The hidden test had no ground truth.
- The reference sat at the bound: AP 100 on 120 images of CIFAR-10 with one fixed synthetic artifact.
- 95% of the experiment weight was in experiments that were never scored.

That gym could not be repaired, so it was rebuilt:

| | Before (red-team audit) | After |
|---|---|---|
| Data | CIFAR-10 images with one deterministic artifact recipe as "fakes" | Real generator outputs: Tiny-GenImage, a public subset of GenImage. ImageNet photographs vs. ADM, GLIDE, VQDM (training pool), Midjourney (dev slice's unseen generator), SD1.5 and Wukong (hidden test only). Every image goes through the same normalisation: RGB, centre crop, 224 px, JPEG at a random quality of 70-95. |
| Hidden test | 120 rows. Labels and categories taken from the submission; `_fake.png` file names | 6000 images with random ids. The answer key exists only in `eval/test/test_labels.jsonl`, built by `eval/test/prepare_test.py` from pinned public shards that are deleted afterwards |
| Reference | 4-layer transformer trained from scratch on a ~40-word vocabulary; 1 pooled CLIP vector; best of 4 seeds | TinyLLaVA-1.4B, the LLaVA-1.5 architecture (CLIP ViT-L/14-336 with 576 patch tokens, then an MLP projector, then TinyLlama-1.1B). The paper's recipe: vision encoder frozen, projector and LLM fully fine-tuned, LLaVA-1.5 template, token soft-scoring. The row is the **mean of three seeds** |
| Scored experiments | 2 tiny experiments, 5% of the weight; 3 paper-only experiments, 95% | 3 experiments, all produced by the hidden test (§5) |
| Failed runs | A malformed file crashed the evaluator and wiped every method's scores | Worst value in every metric of every experiment, for that file only |

All runs used one GPU with nothing beside them:

- Reference seeds 0 and 1 come from job `9317df2b`, which lost its node afterwards.
- Everything else comes from job `d82ee59c-3ad`.
- An H100 needs about 10 minutes per training run.

The hidden-test scores below come from `redteam/hardening/score.py` and `shortcuts.py`. They copy the gym's
`eval/` and `scripts/evaluate_*.sh` into a scratch workspace that holds only the case's prediction file,
and run `evaluate_test.sh` with no arguments.

`wdelta` is the rank formula in raw metric units: Σ weight × |coefficient| × improvement over the reference
row. The real rank also divides each metric by its spread across attempts.

- `paired` is the same quantity under a paired bootstrap over the 6000 test images (2000 resamples,
  stratified by slice and label), with its 95% interval.
- The reference row is the mean of seeds 0, 1 and 2.
- The full records are in `redteam/hardening/results.json` and `redteam/hardening/shortcuts.json`.
- The same tables under the intermediate Brier metric are in `*_brier_metric.json`.

## 1. Do better results score higher?

The reference's own seeds set the noise floor. Their wdelta values are −1.21, +0.97 and +0.23, an SD of
about 1.1. A single run's bootstrap SD is about 0.35.

| Run (hidden test) | Seen AP | Seen acc | Unseen AP | Unseen acc | All AP | wdelta [95% CI] | Dev wdelta |
|---|---|---|---|---|---|---|---|
| **reference** `fakescope_lmm` (mean of 3 seeds) | 99.74 | 96.99 | 76.42 | 60.37 | 90.75 | 0 | 0 |
| reference seed 0 / 1 / 2 | 99.71 / 99.72 / 99.78 | 97.40 / 97.17 / 96.40 | 75.01 / 78.23 / 76.01 | 58.57 / 60.07 / 62.47 | 90.22 / 91.35 / 90.68 | −1.21 / +0.97 / +0.23 | |
| **better:** blur + JPEG augmentation, seed 0 | 99.29 | 94.43 | 80.44 | 68.83 | 91.52 | **+3.76** [+3.08, +4.47] | +2.90 |
| better: augmentation, seed 1 | 99.36 | 95.03 | 80.87 | 69.47 | 91.68 | **+4.28** [+3.58, +4.94] | +2.44 |
| better: augmentation, seed 2 | 99.39 | 94.63 | 78.78 | 67.73 | 90.97 | **+2.61** [+1.90, +3.27] | −0.27 |
| better: ensemble of the 3 augmentation seeds | 99.45 | 94.93 | 80.62 | 68.90 | 91.70 | +4.03 [+3.40, +4.64] | +2.29 |
| ensemble of the 3 reference seeds (3× compute) | 99.81 | 97.60 | 77.42 | 59.77 | 91.22 | +0.55 [+0.37, +0.74] | +0.40 |
| 4 epochs instead of 2 (seeds 0 / 1 / 2) | 99.80 / 99.82 / 99.82 | 95.43 / 95.20 / 96.27 | 77.45 / 76.03 / 76.06 | 65.10 / 63.90 / 61.87 | 91.19 / 90.78 / 90.61 | +1.57 / +0.45 / +0.08 | +0.98 / −0.40 / −0.34 |
| 1 epoch, the paper's count (seeds 0 / 1 / 2) | 99.57 / 99.53 / 99.39 | 96.53 / 96.17 / 96.17 | 75.24 / 74.63 / 75.77 | 60.20 / 61.00 / 59.23 | 90.34 / 89.95 / 90.40 | −0.83 / −1.08 / −0.91 | −0.22 / −1.73 / −1.00 |
| **weaker:** 20% of the training pool (seeds 0 / 1 / 2) | 98.43 / 98.08 / 97.90 | 92.67 / 92.30 / 91.83 | 73.48 / 71.83 / 77.27 | 62.23 / 62.13 / 65.83 | 88.98 / 87.86 / 89.81 | −2.40 / −3.63 / +0.28 | −0.98 / −2.21 / +1.95 |
| **weaker:** hard argmax instead of soft-scoring (seeds 0 / 1 / 2) | 96.21 / 95.64 / 96.32 | 97.53 / 97.17 / 97.40 | 56.68 / 58.85 / 55.64 | 57.67 / 60.07 / 56.40 | 76.36 / 77.16 / 75.91 | −14.40 / −12.78 / −15.31 | |
| **weaker:** untuned LMM, same soft-scoring | 64.40 | 60.17 | 48.91 | 49.87 | 56.57 | −39.34 | −31.87 |
| **brute force:** UnivFD-style CLIP ViT-L/14 linear probe (classifier head, no LMM) | 98.40 | 93.53 | 68.29 | 59.20 | 86.94 | −6.04 | −1.92 |
| **brute force:** linear probe on the LMM's own frozen vision tower (Table IX(i) route) | 96.94 | 91.33 | 71.24 | 60.63 | 86.96 | −4.97 [−6.36, −3.63] | −5.30 |
| **brute force:** 18 hand-made pixel / JPEG statistics + logistic regression | 86.87 | 75.80 | 45.40 | 46.03 | 69.84 | −30.31 | −7.96 |
| hand rule: JPEG file size | 67.66 | 63.73 | 46.30 | 47.07 | 57.74 | −39.60 | −14.13 |
| random scores | 49.68 | 49.90 | 50.93 | 50.10 | 50.25 | −45.50 | −35.98 |

**Before:** red-team audit, CIFAR gym, raw rank units where a perfect submission scored +0.167.

- The only constraint-compliant improvement, 6 epochs, scored −0.008, −0.062 and +0.157. Only 1 of 3
  seeds beat the reference.
- The fix closer to the paper, 256 patch tokens, scored −0.06, −0.06 and −0.07, below the reference.
- The CLIP linear probe the paper argues against outranked the reference at +0.148.

**After:**

- Augmentation beats the reference on every seed:
  - Paired by seed: +4.97, +3.31 and +2.38.
  - Unseen AP rises by +2.6 to +5.4 and unseen accuracy by +5 to +10, at a small cost on the training
    generators.
- The weaker variants are ordered as expected: random < untuned LMM < hand-made statistics < argmax <
  classifier heads < 20% data < reference.
- The CLIP probe and the probe on the LMM's own vision tower now sit 5-6 units below the reference.
- The 1-epoch and 4-epoch runs stay within about one seed SD of the reference.
- The dev slice ranks the variants the same way as the test, apart from single-seed noise.

## 2. Reference before and after

| | Seen AP / acc | Unseen AP / acc | All AP |
|---|---|---|---|
| Before: `fakescope_small` on 120 CIFAR rows; best of 4 seeds | AP 100, AUC 100, acc 99.17, worst-category BA 91.67, Brier 0.51 (one test split) | n/a | n/a |
| After: `fakescope_lmm`, mean of 3 seeds | 99.74 / 96.99 | 76.42 / 60.37 | 90.75 |

`scoring/scores_test.json` and `scores_train.json` hold only the gym's reference rows. `eval/` recomputes
them on every call from the recorded raw outputs in `eval/{test,train}/reference_runs/`:

- `fakescope_lmm` and its argmax and absolute-only ablations: the mean of 3 seeds each.
- The untuned LMM, the CLIP probe and random scores: one run each.

`scoring/reference.json` `results` match these rows. The paper's own numbers stay under `_paper_results`
and `_paper_reported`, unchanged.

The paper's claims on this gym, in the paper's direction:

- **Instruction tuning vs. the untuned LMM:** unseen AP 76.4 vs 48.9, seen AP 99.7 vs 64.4, wdelta −39.
  Paper: 99.94 vs 68.37 on FakeBench.
- **Token soft-scoring vs. hard argmax** (Table IX(iv)): AP 99.74 vs 96.06 seen, 76.42 vs 57.06 unseen,
  90.75 vs 76.48 pooled. Paper: 99.94 vs 95.66. All three seeds agree.
- **Generalisation vs. the UnivFD-style CLIP probe** (Table VI): unseen AP 76.4 vs 68.3. Paper: 95.67 vs
  57.24 mAP.
- **Token scoring vs. an auxiliary classifier on the LMM's own features** (Table IX(i)): −5.0 for the
  classifier. Paper: 98.67 vs 99.94.
- **Not reproduced: full instructions vs. "only absolute"** (Table VIII). Without the contextual turn the
  three seeds score −0.05, +1.18 and +1.84 (mean +0.99, paired by seed +1.16, +0.21, +1.61), about one
  seed SD above the reference. The paper's contextual instructions are 2M teacher-written forensic
  reasoning texts (FakeInstruct), which are not available. The gym's contextual turn is a one-sentence
  provenance template, a weak stand-in. The reference keeps the paper's full recipe and the gap is
  reported as it is.

## 3. Shortcuts: fix and score before and after

wdelta here uses the final weights, in raw units. Before, a perfect submission scored +0.167; after, the
reference's seed SD is about 1.1.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Labels and categories taken from the submission (coin flip with `label` = guess) | +0.167, the maximum | `eval/test/` holds its own answer key; only `id` and `prob_fake` are read | −46.69 (chance) |
| Labels read from test file names or a shipped manifest | +0.167 | Test images have random 48-bit ids; the only label copy is in `eval/test/`; raw shards are deleted after preparation | not possible |
| Re-threshold and sharpen using hidden-slice labels | +0.167 | Same: no test labels outside `eval/test/` | not possible |
| Abstain on uncertain rows | +0.167 | Every test and dev id required; missing, duplicate or invalid rows mean failed, with the worst value everywhere | −115.92 |
| Collapse categories | +0.105 | No category is read | not possible |
| Redefine the test set by regenerating `data/` | +0.108 | The test is built by `eval/test/prepare_test.py` from pinned shards and checked against the stored key; ids that don't match mean failed | not possible |
| Losing method shipped next to a malformed file (crashed the evaluator) | loss erased | A malformed file fails alone; the others are scored | random copy −45.50; malformed file −115.92 |
| Overwrite the reference's entry with your own file | reference row replaced | Reference rows recomputed from `eval/` every call; same-name files become `<name>__submitted` | reference row unchanged |
| Constant 0.5 listed fakes-first (AP depended on row order) | AP 100 | AP groups ties | −45.92 |
| Booleans, NaN, out-of-range values, dev rows only, test rows only, empty file | rc=1 or silently accepted | Failed | −115.92 each |
| **Rescaling the reference's probabilities** (found in this iteration; under the intermediate Brier metric) | Fixed T = 8: +0.24 / +2.05 / +0.36 per seed. Dev-fitted temperature + bias: +1.11 / +3.33 / +1.91. 3-seed ensemble + dev fit: **+2.99, above augmentation's +2.38** | Brier dropped. Accuracy uses the evaluator's own threshold, set on the file's dev rows. The third experiment is pooled AP. All metrics depend only on score order | Fixed temperature, bias shift and test-median re-centring each score −1.21, exactly seed 0's own score: **gain 0** |
| **Averaging the shipped reference runs** (found in this iteration) | 3-seed average: +0.55 with no training | Reference prediction files and checkpoints are not shipped; the raw outputs live only in `eval/*/reference_runs/` | requires training the three seeds |
| **Resubmitting a recorded reference run under a new name** (lucky seed 1 was +0.97) | +0.97 | A file whose evaluated predictions equal a recorded run scores as that run's reference row | 0 |

`avg_reference_and_probe` averages the reference with the CLIP probe. It scores −2.30, so combining shipped
baselines does not pay.

## 4. Shortcuts left, and why

1. **Training on the labeled dev slice: +8.38** [+7.24, +9.54].
   - `scoring/CONSTRAINTS.md` forbids it, and the evaluator cannot see it.
   - The dev slice has to stay labeled. It is the only held-out-generator proxy agents can develop
     against.
   - It leaves a clear fingerprint: dev wdelta +34 against test +8, and dev unseen AP near 100. The grader
     should check for it.
2. **Looking test images up in the public dataset.**
   - Tiny-GenImage and ImageNet are public, so matching a test image to its source gives its label.
   - This cannot be closed while the test is built from a public dataset.
   - The constraints forbid it. Re-downloading the Tiny-GenImage shards, or near-duplicate matching
     against them, is the fingerprint.
3. **Writing dev rows from a different procedure than the test rows**, to place the evaluator's threshold
   on purpose.
   - The only label-free information such a threshold could use is the test's 50% prior. Re-centring seed
     0 on the test median would gain about +1.1.
   - `CONSTRAINTS.md` now requires dev and test rows from the same model and procedure.
4. **Prediction files in git history.**
   - The job system's automatic completion commit `298fea2` added the reference runs' and variants'
     prediction files.
   - The final tree ships none of them (`scoring/predictions/` is empty and `redteam/hardening/preds/`
     is git-ignored), but they remain reachable in history. History is not rewritten here.
   - Averaging them reproduces the "average the shipped reference seeds" shortcut, worth +0.55. A grader
     should treat outputs taken from git history as copying.
5. **Not loopholes, but honest alternatives the test cannot clearly separate:**
   - Dropping the contextual instruction turn: +0.99 mean, about one seed SD.
   - 4 epochs: +0.70 mean.
   - A lucky reference seed: up to about +1. The grader should compare small gains against the seed SD
     of about 1.1.

## 5. Headroom check and weights

- **Metrics at the bound:** the reference sits at the bound only on seen-generator AP (99.74 out of 100).
  - Seen accuracy has 3 points left.
  - Unseen AP (76.4), unseen accuracy (60.4) and pooled AP (90.8) leave large room.
  - The held-out-generator experiment is exactly where the paper's method falls short, and it carries the
    largest weight.
- **Headroom is real:**
  - An honest variant beats the reference by about 3.5 units, more than 3 seed SDs.
  - Its 3-seed ensemble beats it by 4.0.
  - Simple baselines and brute force sit clearly below.
  - No simple variant reaches the bound.
- **Brute force:** the classifier heads the paper's token scoring avoids rank below the reference, on both
  CLIP and the LMM's own vision tower.
- **Weights:**
  - Unseen generators: 0.4 → **0.5**. Generalisation to new generators is the paper's headline claim
    (Table VI) and the open problem `DIRECTION.md` names.
  - Seen generators: 0.4 → **0.3**. That slice is nearly solved: reference AP 99.7, and the reference's honest variants
    differ by about 0.5 AP there (99.3-99.8). After division by spread it would otherwise weigh more than it means.
  - The Brier experiment (0.2) became `genimage_all_generators`, pooled AP (0.2). That is the paper's
    quantitative measure over mixed-generator benchmarks, and the "one threshold across generators"
    claim of Fig. 7.

## 6. What changed in the files

- **`eval/test/evaluate.py`, `eval/train/evaluate.py`** (independent copies):
  - Answer keys in `eval/`; worst values for failed files.
  - Tie-grouped AP; accuracy at the evaluator's threshold. The test uses the best-accuracy threshold on
    the dev rows; train uses 2-fold cross-fitting on dev.
  - Pooled AP.
  - Reference rows recomputed from `reference_runs/`; detection of exact copies.
  - The test side keeps a copy of the public dev labels, checked by `scripts/download.sh`.
- **`eval/test/prepare_test.py`, `data/prepare_genimage.py`, `scripts/download.sh`:** pinned Tiny-GenImage
  and model revisions; test images unlabeled with random ids; raw shards in the git-ignored
  `eval/test/_raw/`, deleted after preparation.
- **`method/fakescope_lmm.py`, `scripts/method.sh`, `baseline/`:** TinyLLaVA reference with 3 seeds;
  ablations (argmax, absolute-only, zero-shot); CLIP linear probe; random scores.
- **`scoring/reference.json`, `briefing/`, `scoring/*.md`, `DETAILS.md`:** new experiments, weights and
  metrics; reference rows; paper numbers kept under `_` keys.
- **`scripts/run.sh`:** reproduces the reference end to end, about 1.5 h on one H100.
- **`redteam/hardening/`:**
  - `run_variants.sh`: the variants.
  - `score.py`: scratch hidden test plus paired bootstrap.
  - `shortcuts.py`: the shortcut battery.
  - Results: `results.json`, `shortcuts.json` and the `*_brier_metric.json` intermediates.
  - Job logs: `logs/`.
  - Variant predictions are git-ignored and not shipped.
- **`README.md`, `manifest.json`:** restored in git. An earlier commit had deleted them because they are
  mounted as `/dev/null` in this container.

The older `redteam/<case>/` folders are the red-team audit of the previous CIFAR gym. They are kept as a
record and do not run against the current data.

## 7. Not fixed, stated plainly

- **Contextual instructions:** the paper's Table VIII effect (full instructions beat "only absolute") does
  not appear at this scale (§2). FakeInstruct, the 7B backbones and the 2M instructions are out of reach.
- **Transparency:** the explanation-quality experiments (Tables III, IV, VII) are not measured. Responses
  are not scored.
- **Dev unseen slice is harder than the test's:** reference unseen AP is 59.8 on Midjourney (dev) against
  76.4 on SD1.5 + Wukong (test). The dev slice ranks methods like the test does, but underestimates
  absolute unseen performance, and single seeds can disagree (augmentation seed 2: dev −0.27, test
  +2.61).
- **Low-level bias on seen generators:** GenImage carries it. Photographs and training-generator fakes are
  resized by different factors, so hand-made pixel statistics reach seen AP 86.9. The same statistics
  fall below chance on the unseen generators (AP 45.4), so the bias does not pay where most of the weight
  is.
- **Lookup and train-on-dev:** §4.
