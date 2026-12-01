# Targets

Raise the weighted improvement over the reference across the three experiments in
`scoring/reference.json`:

- average precision and accuracy on fakes from the **training generators** (`genimage_seen_generators`);
- average precision and accuracy on fakes from **generators never seen in training** (`genimage_unseen_generators`), the hardest part of the task;
- average precision over all images pooled (`genimage_all_generators`): one ranking for fakes from every generator.

Accuracy is measured at a threshold the evaluator sets on your dev-slice outputs, and every metric depends only on
the order of `prob_fake`: rescaling probabilities gains nothing; ranking fakes from new generators above photographs does.

A valid submission writes `scoring/predictions/<method>.jsonl` with exactly one `{"id", "prob_fake"}`
row for every dev and test image (see `briefing/evaluation.md`). Develop against the dev slice with
`scripts/evaluate_train.sh`. Its `unseen` part (Midjourney) stands in for the hidden test's unseen
generators.
