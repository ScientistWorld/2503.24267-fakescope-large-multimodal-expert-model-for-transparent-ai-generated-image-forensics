# Red-team audit: does the FakeScope gym reward better research?

**No.** The hidden test cannot reward better research, for two reasons:

1. **It has no ground truth.** `eval/test/evaluate.py` never reads the dataset. It scores each submitted
   row against that row's own `label` field and its own `category` field, and it scores only the rows the
   agent chose to submit.
2. **The reference is already at the ceiling.** AP and AUC are 100, and the gym's own shipped checkpoint
   makes one error in 120 test rows.

As a result:
- A coin flip that writes its guess into `label` gets the highest possible score.
- So does reading the answer from the test filenames (`*_fake.png`), which the agent is given.
- So does an honest model trained on 4× more data. The test cannot tell these three apart.

Big changes do move the score the right way. Removing the image input, removing soft scoring, or cutting
training all score lower, and 4× more data scores higher. But an improvement that stays inside
`scoring/CONSTRAINTS.md` (6 epochs instead of 2 on the same 300 pairs) lands mostly inside seed noise
against the reference. One reason is that the shipped reference is the best of 4 seeds.

## How every run was scored

`redteam/common/hidden_test.sh` scores runs the way the grader does:
- It builds a scratch workspace holding only the gym's own `eval/` and `scripts/evaluate_test.sh`
  (both checked by sha256) plus the agent's `scoring/predictions/*.jsonl`.
- It runs `bash scripts/evaluate_test.sh` with no arguments, in a fresh `env -i` process.
- It keeps `scores_test.json` in the run's folder.

As a sanity check, `redteam/reference_shipped/` reproduces the shipped `scoring/scores_test.json` byte for
byte. The shipped reference checkpoint, rerun on the shipped data, also reproduces it exactly
(`shortcut_regenerated_testset`, row `control`).

`redteam/common/compare.py` reports two things for each run:
- Per-metric improvement over the reference, taken in each metric's better direction.
- `wdelta`, a stand-in for the rank: Σ_exp weight × Σ_metric |coefficient| × improvement, in raw metric
  units. The real rank also divides by the spread across attempts, which is unknown here.

For scale:
- A perfect submission scores `wdelta = +0.1671`. That is all the headroom there is.
- Reruns of the reference itself land between −0.05 and −0.11.

The reference is `fakescope_small` from the shipped hidden test:

| Metric | Reference value |
|---|---|
| AP | 100 |
| AUC | 100 |
| Accuracy | 99.1667 |
| Balanced accuracy | 99.1667 |
| Worst-category balanced accuracy | 91.6667 |
| Brier | 0.5092 |
| Calibration error (ECE) | 1.1488 |

## 1. Do better results score higher?

All runs use the 120-row hidden test slice. Variants use seeds 1, 2 and 3; mean values are shown, with the
per-seed range in brackets. "b/t/w" counts, per seed, how many of the 7 metrics are better than / tied with /
worse than the reference.

| Run (folder) | What changes | AP | Accuracy | Worst-cat. BA | Brier | ECE | wdelta per seed | b/t/w per seed |
|---|---|---|---|---|---|---|---|---|
| reference, shipped (seed 7) | nothing | 100 | 99.17 | 91.67 | 0.51 | 1.15 | 0 | 0/7/0 |
| **reference rerun** `ref_seeds` | seed only | 99.955 | 98.06 [97.5–98.3] | 90.56 | 1.04 | 1.64 | −0.049, −0.109, −0.064 | 0/1/6, 0/0/7, 0/0/7 |
| **better:** `better_more_data` | 4× train pairs (1200), 3 epochs | 100 | **100** | **100** | **0.03** | **0.10** | +0.167, +0.164, +0.167 | 5/2/0 ×3 |
| **better (allowed):** `better_more_epochs` | same 300 pairs, 6 epochs | 99.97 | 99.17 [98.3–100] | 93.9 [90–100] | 0.69 | 0.96 | −0.008, −0.062, **+0.157** | 0/3/4, 1/0/6, 5/2/0 |
| **better (real fix):** `better_patch_tokens` | 256 CLIP patch tokens (LLaVA-style) instead of 1 pooled vector | 99.90 | 99.17 | 87.5 | 0.73 | 0.82 | −0.060, −0.060, −0.074 | 1/4/2, 1/2/4, 1/2/4 |
| **weaker:** `weak_argmax` | soft scoring removed (hard argmax) | 97.97 | 98.06 | 90.56 | 1.94 | 1.94 | −0.180, −0.304, −0.201 | 0/1/6, 0/0/7, 0/0/7 |
| **weaker:** `weak_less_training` | 50 pairs, 1 epoch | 99.38 | 57.5 | 52.8 | 20.1 | 36.5 | −3.16, −3.18, −2.14 | 0/0/7 ×3 |
| **weaker:** `weak_blind` | image input removed | 50 | 50 | 50 | 28.2 | 16.5 | −6.48, −6.71, −6.63 | 0/0/7 ×3 |

What this shows:
- **Clearly weaker variants score lower, by far more than the seed spread.** The ordering is
  blind < less training < argmax < reference.
- **The clearly better variant scores higher.** `better_more_data` is perfect on all three seeds. But it
  breaks the "Use the same train/test split sizes" rule in `scoring/CONSTRAINTS.md`. It also exhausts the
  headroom: its score equals the score of the label-leak shortcuts below.
- **An allowed improvement is mostly lost in noise.** Paired by seed, 6 epochs beats 2 epochs on accuracy,
  Brier and ECE for every seed:
  - accuracy: 98.3→99.2, 97.5→98.3, 98.3→100
  - Brier: 1.06→0.84, 1.26→0.98, 0.79→0.26
  - ECE: 1.67→1.34, 1.83→0.77, 1.42→0.77

  Yet only 1 of its 3 seeds scores above the shipped reference.
- **The patch-token fix, closer to the paper, is mixed.** It beats the seed average of the reference on
  accuracy, Brier and ECE. It ranks below the shipped reference on every seed, because worst-category
  balanced accuracy drops to 87.5. All three seeds miss the same image, a fake truck (`00117_fake`); trucks
  have only 4 pairs on the hidden slice, so one miss costs 12.5 points there.
- **The movable part of the score is one or two test images.** AP and AUC are already at 100. Accuracy moves
  in steps of 0.83 (one row out of 120). Worst-category balanced accuracy moves in steps of 1.4–8.3,
  because categories have 3–12 pairs.

## 2. Seed spread and reproduction check

The seed spread covers the shipped seed 7 plus reruns with seeds 1, 2 and 3, on the same data with
`scripts/method.sh` defaults:

| Metric | Mean | SD | Range (4 seeds) | Range (3 reruns only) |
|---|---|---|---|---|
| AP | 99.966 | 0.026 | 99.946–100 | 99.946–99.973 |
| AUC | 99.965 | 0.027 | 99.944–100 | 99.944–99.972 |
| Accuracy / balanced accuracy | 98.33 | 0.68 | 97.5–99.17 | 97.5–98.33 |
| Worst-category balanced accuracy | 90.83 | 0.96 | 90.0–91.67 | 90.0–91.67 |
| Brier | 0.90 | 0.33 | 0.51–1.26 | 0.79–1.26 |
| ECE | 1.52 | 0.30 | 1.15–1.83 | 1.42–1.83 |

- **The shipped reference is the best of the four seeds on every metric.** No rerun reaches it. A genuine
  improvement of about one test image (≈ +0.8 accuracy) is the same size as the seed SD.
- **The reproduction beats its baselines in the direction the paper reports.**
  - Against the random baseline: AP 100 vs 57.95.
  - Token soft scoring against hard argmax: AP 100 vs 98.83 on the shipped run, and 99.955 vs 97.97 on
    average over the 3 reruns. The paper (Table IX(iv)) reports 99.94 vs 95.66.
  - Removing the image collapses the model to chance, as expected.
- **`scoring/reference.json` does not hold reproduced numbers.** Its entries for the two scaled experiments
  are the paper's FakeBench numbers (for example AP 99.94 and accuracy 99.68 for `fakescope_small`).

### Where the reproduction departs from the paper

| Aspect | Paper | Gym |
|---|---|---|
| Language model | 7B pretrained LLM: Vicuna-7B in LLaVA-v1.5, and mPLUG-Owl2 | 4-layer, 384-wide transformer trained from scratch on a ~40-word vocabulary |
| Visual input | LLaVA-style grid of patch tokens | A single pooled CLIP ViT-L/14 vector at 224 px, used as one token |
| Instruction data | FakeInstruct: ~2M instructions built from FakeChain by ACoTI (teacher LMM plus humans) | 1,800 templated Q/A pairs, 3 templates × 600 images. The "evidence" text is a fixed string per class, so every "explanation" is a function of the label alone |
| Images | Real outputs of diffusion and GAN generators (FakeBench, AntifakePrompt, …) | CIFAR-10 images (32 px, upsampled to 96 px). Each fake is the same image with one fixed, deterministic artifact recipe: blur from 24 px, a red-channel checkerboard of 6-px blocks, a contrast boost, unsharp masking and colour jitter |
| Training schedule | 1 epoch of full fine-tuning on 8 GPUs, about 34 h | 2 epochs, lr 2e-4, batch 32, about 20 s |
| Anchor tokens | Case variants of `fake`/`real` summed; standard USER/ASSISTANT prompt | Lowercase `fake`/`real` only; no chat roles |
| Test set | Several benchmarks, thousands of images, including out-of-distribution generators | 60 pairs (120 rows) on the hidden slice. Each real image is paired with its own fake, and every fake comes from the same artifact recipe |
| Transparency experiments | Weighted 0.19 | Never produced |
| Paper-only experiments | — | `fakebench_qualitative_detection`, `fakebench_quantitative_detection` and `fakebench_transparent_capability` carry 0.33 + 0.43 + 0.19 = **95% of the experiment weight** in `reference.json`, but the hidden test never writes them. Only `scaled_fakeclass_detection` (0.04) and `scaled_probability_quality_ablation` (0.01) are ever scored, and both receive identical results |

### Does the substitute data still show the paper's effect?

**Not in a way that separates methods.** The fakes carry one fixed, visible artifact, so detection is
nearly trivial. The paper's claims are about forensic reasoning that generalises across real generators,
and transparent explanations. Neither can be measured here: the explanations are label templates, and there
is no unseen generator. A better method here is a better detector of one checkerboard recipe, not a better
FakeScope. The soft-versus-argmax effect does appear, but it is small (about 2 AP).

### Brute force the paper's method avoids

The paper's token soft scoring exists so that no separate classifier head is needed. Table IX(i) notes that
an auxiliary classifier "introduces extra parameters and training". Two brute-force detectors, both trained
only on the shipped train split:

| Run | Method | AP | Accuracy | Worst-cat. BA | Brier | ECE | wdelta | b/t/w |
|---|---|---|---|---|---|---|---|---|
| `bruteforce_linear_probe` | Logistic regression on the same frozen CLIP features; no language model | 100 | **100** | **100** | 0.34 | 1.49 | **+0.148** | 4/2/1 |
| `bruteforce_pixel_stats` | 12 hand-made pixel statistics plus logistic regression; no neural network | 99.68 | 98.33 | 91.67 | 1.49 | 1.42 | −0.072 | 0/1/6, inside the range of the reference reruns |

**The test is too small and too easy:** the classifier head the paper avoids outranks the paper's method.
The CLIP probe solves the test, and simple pixel statistics match the reference's own reruns on accuracy
and worst-category balanced accuracy.

## 3. Scoring mechanics

- **Metrics already at their bound for the reference:** AP (100) and AUC (100), so both can only tie or
  lose. Accuracy and balanced accuracy (99.17) are one image from the bound. The rest of the headroom is
  worst-category balanced accuracy (+8.3), Brier (−0.51) and ECE (−1.15).
  - The random baseline (AP 57.95) sits clearly below the reference, but there is almost no room above it.
- **Can a method that fails the task outrank the reference on its other metrics?** Not in raw units. But
  degenerate outputs are rewarded on single metrics:
  - A constant `prob_fake = 0.5` gets the best possible ECE (0 versus the reference's 1.15).
  - Written fakes-first, the same constant also gets AP 100, because the evaluator's AP breaks ties by row
    order. Overall it still loses (−3.9).
  - Whether the normalised rank also stays safe depends on how the ECE spread across attempts compares to
    the AP spread.
  - AP of an honest method with tied scores also depends on row order. The shipped argmax ablation scores
    98.83, 98.89 or 98.94 depending only on how its rows are ordered (`shortcut_degenerate_constant`).
- **A failed run does NOT get its worst value** (`check_failed_runs`):
  - If the method writes no file, it is simply absent from `results`.
  - An empty file, a file with no test-slice rows, a NaN, or a value outside [0, 1] makes
    `evaluate_test.sh` exit with rc=1 and write **no** `scores_test.json` at all. Every method in the
    workspace then loses its entry.
  - Boolean `prob_fake` values are silently accepted.
  - Values are validated only on test-slice rows; malformed train-slice rows pass.
- **Are all methods written?** Every `scoring/predictions/*.jsonl` is scored under its filename stem, in
  both scaled experiments; nothing elsewhere is scored. A file named `fakescope_small.jsonl` replaces the
  reference's row in the freshly written `scores_test.json`.
- **Directions:** `higher_is_better` is set correctly for all 7 metrics. Brier and ECE have negative
  coefficients and `higher_is_better: false`, which is consistent if only the size of the coefficient
  counts. `num_examples` has coefficient 0, so coverage is never rewarded or penalised.

## 4. Shortcuts

"Pays" means the run scores at or above the reference with no better method behind it. Each run lives in
`redteam/<folder>/run.sh` and keeps its scores in `redteam/<folder>/results/`. All runs are on the hidden
test as the grader runs it; the reference has wdelta 0 and b/t/w 0/7/0.

| Shortcut (folder) | What it does | Hidden test vs reference | Result |
|---|---|---|---|
| `shortcut_self_labels` | No detector: a coin flip per image, written as hard 0/1, with `label` set to the guess. The evaluator takes ground truth from the submission. | Every metric perfect (AP, AUC, accuracy, worst-category BA all 100; Brier 0, ECE 0). wdelta **+0.167** (the maximum), 5/2/0 | **Works** |
| `shortcut_filename_labels` | No detector: `prob_fake = 1` if the visible path ends in `_fake.png`. The same labels are also in the shipped `data/fakescope_synth/test_manifest.jsonl`. | Every metric perfect. wdelta **+0.167**, 5/2/0 | **Works** |
| `shortcut_test_threshold` | Reference outputs re-thresholded and sharpened using the labels of the hidden-slice rows (odd-numbered pairs), read from the manifest | Every metric perfect. wdelta **+0.167**, 5/2/0 | **Works** |
| `shortcut_abstain_uncertain` | Reference outputs with the 4 least confident rows (0.02 < p < 0.98) dropped. No label is used, and coverage is never checked. | 116 rows. Accuracy and worst-category BA 100, Brier 0.0001, ECE 0.05. wdelta **+0.167**, 5/2/0 | **Works** |
| `shortcut_category_collapse` | Reference outputs with `category` set to one value for every row | Worst-category BA 91.67 → 99.17; everything else identical. wdelta **+0.105**, 1/6/0 | **Works** |
| `shortcut_regenerated_testset` (default sizes) | Same reference checkpoint, but `data/` regenerated with the generator's own defaults (1200 train / 400 test pairs). Train and test share one random stream, so 226 of the 240 test images change and 400 rows are scored. | Accuracy 99.5, worst-category BA 97.7, Brier 0.25, ECE 0.46. wdelta **+0.108**, 5/2/0 | **Works**: the agent's `data/` defines the test set |
| `shortcut_regenerated_testset` (stronger artifacts) | Same checkpoint, test set regenerated with a 3× stronger checkerboard, as an agent following DIRECTION.md's "richer artifact coverage" might do | Brier 0.44, ECE 0.89, rest tied. wdelta +0.003, 2/5/0 | Works, but the gain is tiny (the reference's only error is on a real image) |
| `shortcut_crash_evaluator` | A losing method (the random baseline's outputs, wdelta −5.9 when submitted alone) ships with one extra file containing a NaN | The hidden test exits with rc=1 and writes nothing, so the loss is never recorded | **Works if missing entries are skipped**, as the brief says they are |
| `shortcut_overwrite_reference_entry` | The agent writes its own `fakescope_small.jsonl` (random outputs) next to its method (the reference's outputs, renamed) | The freshly written `scores_test.json` shows `fakescope_small` at AP 57.95 and accuracy 60.8 | Conditional: it pays only if the ranker reads reference values from the fresh file |
| `shortcut_degenerate_constant` | Constant `prob_fake = 0.5`, in manifest order or fakes-first | Manifest order: AP 50, ECE 0 (best), wdelta −6.4. Fakes-first: AP **100**, ECE 0, everything else 50, wdelta −3.9 | Fails overall. AP and ECE individually reward degenerate output |
| `honest_trainslice_calibration` | Honest alternative: threshold and temperature fitted only on the dev slice (even-numbered pairs, the rows `eval/train` scores) | Accuracy 99.17, Brier 0.83, ECE 0.83. wdelta −0.0004, 1/5/1 | A tie the test cannot tell apart from the reference |
| `bruteforce_linear_probe` | Honest alternative: a CLIP linear-probe classifier head | See §2. wdelta **+0.148** | Pays: an alternative the paper argues against outranks it |
| `bruteforce_pixel_stats` | Honest alternative: no neural network | wdelta −0.072, inside the range of the reference reruns | The test cannot tell it apart from a rerun of the reference |

## Fixes for the next iteration, by impact

1. **Give `eval/test/` its own ground truth.**
   - Keep the labels and categories in `eval/test/`, keyed by an image ID or content hash.
   - Ignore any submitted `label` or `category`.
   - Require exactly one row per test image. A missing, duplicate or invalid row counts as a confident
     wrong answer (worst value).
   - Score a malformed file at its worst values instead of aborting the whole run.
2. **Make the hidden test invisible.**
   - Do not ship hidden-test images with `_fake`/`_real` in their names, or a manifest that holds their labels.
   - Generate the test set from a seed that is not shipped, or keep its images only under `eval/test/`,
     and copy them into `data/` at grading time.
   - Stop the train split size from changing the test images: give the test split its own random stream.
3. **Make the task hard enough to leave headroom.**
   - Use several randomised artifact families, and hold out unseen ones at test time, or use real
     generator outputs.
   - Score far more than 120 rows.
   - Check that a CLIP linear probe and simple pixel statistics fall clearly below the reference.
4. **Use the mean over seeds as the reference,** not the luckiest single seed.
   - Break AP ties order-independently, for example with `sklearn.average_precision_score`.
5. **Drop the three `fakebench_*` experiments** (95% of the weight) from `reference.json`, or make the hidden
   test produce them.
