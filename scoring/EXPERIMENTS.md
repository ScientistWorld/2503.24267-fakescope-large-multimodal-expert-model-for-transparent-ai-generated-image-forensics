# Experiments

All experiments score the same prediction files (`scoring/predictions/<method>.jsonl`: one
`{"id", "prob_fake"}` row per dev and test image). Labels come only from `eval/`. A file with a
missing, duplicate or invalid row is scored as failed: the worst value in every metric below.

Two metrics are used:

- `ap`: average precision of `prob_fake` for the fake class (%), tied scores grouped.
- `accuracy`: accuracy (%) of the evaluator's own fake/real decision. The threshold is set by the
  evaluator, not by the method: on the hidden test it is the threshold with the best accuracy on the
  method's own dev-slice outputs, applied unchanged to the test images; on the dev slice each half is
  decided with the threshold that is best on the other half.

Both depend only on the order of the `prob_fake` values, so rescaling probabilities (temperature,
bias, re-centring) changes nothing. Accuracy rewards a score scale that carries over from the dev
slice's generators to the test's.

## genimage_seen_generators (weight 0.3)

Detection of generated images from the generators that the training pool contains.

- Hidden test: 1500 fakes (500 each from the three training generators, new images) + 1500
  photographs. Dev slice: 900 + 900.
- `ap` (coefficient 1.0), `accuracy` (coefficient 0.5).

## genimage_unseen_generators (weight 0.5)

Detection of generated images from generators that appear nowhere in the training data. This
measures whether a detector learned general traces of synthesis rather than one generator's
fingerprint.

- Hidden test: 1500 fakes from two generators that are absent from `data/` (750 each) + 1500 other
  photographs. Dev slice: 900 Midjourney fakes (also absent from the training pool) + 900 photographs.
  The test's unseen generators are different from the dev slice's.
- `ap` (1.0) and `accuracy` (0.5), as above.

## genimage_all_generators (weight 0.2)

Detection over every image at once: a single ranking must place every fake, from any generator,
above every photograph. A detector whose scores for new generators fall below its scores for
photographs loses here even if it ranks well within each slice.

- Hidden test: all 6000 images. Dev slice: all 3600.
- `ap` (coefficient 1.0).
