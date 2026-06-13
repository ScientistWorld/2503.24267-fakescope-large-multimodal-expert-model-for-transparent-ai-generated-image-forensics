from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_predictions(path: Path) -> dict[str, float]:
    rows = read_jsonl(path)
    y_true = [1 if r["label"] == "fake" else 0 for r in rows]
    y_score = [float(r["prob_fake"]) for r in rows]
    y_pred = [1 if r.get("prediction", "fake" if s >= 0.5 else "real") == "fake" else 0 for r, s in zip(rows, y_score)]
    return {
        "accuracy": round(accuracy(y_true, y_pred) * 100.0, 4),
        "ap": round(average_precision(y_true, y_score) * 100.0, 4),
        "auc": round(roc_auc(y_true, y_score) * 100.0, 4),
        "num_examples": int(len(rows)),
    }


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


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
