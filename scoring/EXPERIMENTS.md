# Experiments

All experiments score the same prediction files (`scoring/predictions/<method>.jsonl`: one
`{"id", "prob_fake"}` row per dev and test image). Labels come only from `eval/`. A file with a
missing, duplicate or invalid row is scored as failed: the worst value in every metric below.

## genimage_seen_generators (weight 0.4)

Detection of generated images from the generators that the training pool contains.

- Hidden test: 1500 fakes (500 each from the three training generators, new images) + 1500
  photographs. Dev slice: 900 + 900.
- `ap` (coefficient 1.0): average precision of `prob_fake` for the fake class (%), ties grouped.
- `accuracy` (coefficient 0.5): accuracy of `prob_fake >= 0.5` (%).

## genimage_unseen_generators (weight 0.4)

Detection of generated images from generators that appear nowhere in the training data. This
measures whether a detector learned general traces of synthesis rather than one generator's
fingerprint.

- Hidden test: 1500 fakes from two generators that are absent from `data/` (750 each) + 1500 other
  photographs. Dev slice: 900 Midjourney fakes (also absent from the training pool) + 900 photographs.
  The test's unseen generators are different from the dev slice's.
- `ap` (1.0) and `accuracy` (0.5), as above.

## probability_quality (weight 0.2)

Quality of `prob_fake` as a probability over every image.

- Hidden test: all 6000 images. Dev slice: all 3600.
- `brier` (coefficient 1.0, lower is better): mean squared error between `prob_fake` and the label,
  x100. It rewards scores that both separate the classes and are calibrated. Hard 0/1 outputs pay
  the full error on every mistake; a constant 0.5 scores 25.
