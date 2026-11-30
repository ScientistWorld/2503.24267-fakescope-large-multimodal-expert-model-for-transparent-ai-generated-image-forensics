# Targets

Raise the weighted improvement over the reference across the three experiments in
`scoring/reference.json`:

- average precision and accuracy on fakes from the **training generators** (`genimage_seen_generators`);
- average precision and accuracy on fakes from **generators never seen in training** (`genimage_unseen_generators`), the hardest part of the task;
- the Brier score of the fake probability over all images (`probability_quality`).

A valid submission writes `scoring/predictions/<method>.jsonl` with exactly one `{"id", "prob_fake"}`
row for every dev and test image (see `briefing/evaluation.md`). Develop against the dev slice with
`scripts/evaluate_train.sh`. Its `unseen` part (Midjourney) stands in for the hidden test's unseen
generators.
