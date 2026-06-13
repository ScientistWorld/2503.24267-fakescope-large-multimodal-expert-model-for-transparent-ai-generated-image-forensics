from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_predictions(path: Path) -> dict[str, float]:
    rows = read_jsonl(path)
    y_true = np.array([1 if r["label"] == "fake" else 0 for r in rows], dtype=np.int64)
    y_score = np.array([float(r["prob_fake"]) for r in rows], dtype=np.float64)
    y_pred = np.array([1 if r.get("prediction", "fake" if s >= 0.5 else "real") == "fake" else 0 for r, s in zip(rows, y_score)])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 4),
        "ap": round(float(average_precision_score(y_true, y_score)) * 100.0, 4),
        "auc": round(float(roc_auc_score(y_true, y_score)) * 100.0, 4),
        "num_examples": int(len(rows)),
    }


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
    scores = {
        "experiments": {
            "scaled_fakeclass_detection": {
                "description": "Scaled FakeScope-style binary forensic detection on CIFAR-derived real/synthetic artifact images.",
                "results": methods,
            }
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
