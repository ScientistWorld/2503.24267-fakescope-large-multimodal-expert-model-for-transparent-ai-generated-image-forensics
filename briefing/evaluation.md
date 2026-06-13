# Evaluation

The primary metric is average precision (AP) for the fake class, computed from the submitted `prob_fake` scores. Secondary metrics are ROC AUC and thresholded accuracy at `prob_fake >= 0.5`.

Evaluation reads prediction artifacts from `scoring/predictions/*.jsonl`. Each row must contain:

- `image`: relative image path.
- `label`: ground-truth label, `fake` or `real`.
- `prob_fake`: numeric fake probability.
- `prediction`: predicted label.

`scripts/evaluate.sh` calls only `eval/` code and writes `scoring/scores.json`. It does not regenerate data, train a model, or call code in `method/`.

This workspace uses a scaled substitute dataset because the full benchmark data are not included. The evaluation protocol remains a binary forensic detection task with probability outputs, thresholded labels, and optional natural-language responses.
