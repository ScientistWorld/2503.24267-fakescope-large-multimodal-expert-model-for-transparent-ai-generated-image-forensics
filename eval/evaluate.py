from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_predictions(path: Path) -> dict[str, float]:
    rows = read_jsonl(path)
    y_true = []
    y_score = []
    y_pred = []
    categories = []
    for row in rows:
        label = row.get("label")
        if label not in {"fake", "real"}:
            raise SystemExit(f"{path}: invalid label {label!r}")
        score = float(row["prob_fake"])
        if math.isnan(score) or math.isinf(score):
            raise SystemExit(f"{path}: prob_fake must be finite: {score}")
        if not 0.0 <= score <= 1.0:
            raise SystemExit(f"{path}: prob_fake outside [0, 1]: {score}")
        prediction = row.get("prediction")
        if prediction is None:
            prediction = "fake" if score >= 0.5 else "real"
        if prediction not in {"fake", "real"}:
            raise SystemExit(f"{path}: invalid prediction {prediction!r}")

        y_true.append(1 if label == "fake" else 0)
        y_score.append(score)
        y_pred.append(1 if prediction == "fake" else 0)
        categories.append(str(row.get("category", "unknown")))

    return {
        "accuracy": round(accuracy(y_true, y_pred) * 100.0, 4),
        "ap": round(average_precision(y_true, y_score) * 100.0, 4),
        "auc": round(roc_auc(y_true, y_score) * 100.0, 4),
        "balanced_accuracy": round(balanced_accuracy(y_true, y_pred) * 100.0, 4),
        "worst_category_balanced_accuracy": round(worst_category_balanced_accuracy(y_true, y_pred, categories) * 100.0, 4),
        "brier_score": round(brier_score(y_true, y_score) * 100.0, 4),
        "calibration_error": round(expected_calibration_error(y_true, y_score) * 100.0, 4),
        "num_examples": int(len(rows)),
    }


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def balanced_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    recalls = []
    for label in (0, 1):
        denom = sum(int(y == label) for y in y_true)
        if denom:
            recalls.append(sum(int(y == label and p == label) for y, p in zip(y_true, y_pred)) / denom)
    return sum(recalls) / max(1, len(recalls))


def worst_category_balanced_accuracy(y_true: list[int], y_pred: list[int], categories: list[str]) -> float:
    scores = []
    for category in sorted(set(categories)):
        idxs = [idx for idx, value in enumerate(categories) if value == category]
        if idxs:
            scores.append(balanced_accuracy([y_true[idx] for idx in idxs], [y_pred[idx] for idx in idxs]))
    return min(scores) if scores else 0.0


def brier_score(y_true: list[int], y_score: list[float]) -> float:
    return sum((score - truth) ** 2 for truth, score in zip(y_true, y_score)) / max(1, len(y_true))


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    positives = sum(y_true)
    if positives == 0:
        return 0.0
    ranked = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    hits = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ranked, start=1):
        if label:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def roc_auc(y_true: list[int], y_score: list[float]) -> float:
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    ranked = sorted(zip(y_score, y_true), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        rank_sum_pos += avg_rank * sum(label for _, label in ranked[i:j])
        i = j
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def expected_calibration_error(y_true: list[int], y_score: list[float], bins: int = 10) -> float:
    total = len(y_true)
    if total == 0:
        return 0.0
    error = 0.0
    for idx in range(bins):
        lo = idx / bins
        hi = (idx + 1) / bins
        in_bin = [
            (truth, score)
            for truth, score in zip(y_true, y_score)
            if (lo <= score < hi) or (idx == bins - 1 and score == 1.0)
        ]
        if not in_bin:
            continue
        confidence = sum(score for _, score in in_bin) / len(in_bin)
        empirical = sum(truth for truth, _ in in_bin) / len(in_bin)
        error += (len(in_bin) / total) * abs(confidence - empirical)
    return error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("scoring/predictions"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    methods = {}
    for pred_file in sorted(args.pred_dir.glob("*.jsonl")):
        methods[pred_file.stem] = score_predictions(pred_file)
    if not methods:
        raise SystemExit(f"No prediction files found in {args.pred_dir}")
    experiments = {
        "scaled_fakeclass_detection": {
            "description": "Scaled FakeScope-style binary forensic detection on CIFAR-derived real/synthetic artifact images.",
            "results": methods,
        }
    }
    soft_ablation = {name: methods[name] for name in ["fakescope_small", "fakescope_small_argmax"] if name in methods}
    if soft_ablation:
        experiments["scaled_token_soft_scoring_ablation"] = {
            "description": "Scaled ablation comparing FakeScope token softmax probabilities with hard argmax token decisions.",
            "results": soft_ablation,
        }
    scores = {"experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
