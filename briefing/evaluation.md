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
