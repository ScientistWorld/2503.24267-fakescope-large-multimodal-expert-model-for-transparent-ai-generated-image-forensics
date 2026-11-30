# Evaluation

## What a method writes

One file per method, `scoring/predictions/<method>.jsonl`, with one JSON object per line and exactly
one row for every id in `data/genimage/dev.jsonl` and `data/genimage/test.jsonl`:

```json
{"id": "3f9c0a1b2c4d", "prob_fake": 0.87, "response": "This image is fake."}
```

Only `id` and `prob_fake` are read. Every other field (labels, categories, hard predictions,
self-reported scores) is ignored. Hard decisions are recomputed by the evaluator as
`prob_fake >= 0.5`.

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
| `genimage_seen_generators` | 0.4 | fakes from the training generators + photographs (3000 / 1800) | `ap` (1.0), `accuracy` (0.5) |
| `genimage_unseen_generators` | 0.4 | fakes from generators absent from the training pool + other photographs (3000 / 1800) | `ap` (1.0), `accuracy` (0.5) |
| `probability_quality` | 0.2 | all images (6000 / 3600) | `brier` (1.0, lower is better) |

- `ap`: average precision of `prob_fake` for the fake class, in %. Tied scores are grouped, so row
  order cannot change it.
- `accuracy`: accuracy of `prob_fake >= 0.5` on the balanced slice, in %.
- `brier`: mean squared error between `prob_fake` and the 0/1 label, x100. A constant 0.5 scores 25.

The ranking adds, over experiments, the experiment weight times each metric's coefficient times its
improvement over the reference. Each improvement is taken in the metric's better direction and
normalised by how much that metric varies across ranked attempts.
