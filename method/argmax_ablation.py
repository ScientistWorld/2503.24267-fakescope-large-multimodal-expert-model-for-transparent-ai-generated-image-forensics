from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FakeScope token soft scores into hard argmax-style scores for the paper's soft-scoring ablation."
    )
    parser.add_argument("--input", type=Path, default=Path("scoring/predictions/fakescope_small.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("scoring/predictions/fakescope_small_argmax.jsonl"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as src, args.output.open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            hard_prob = 1.0 if float(rec["prob_fake"]) >= 0.5 else 0.0
            rec["prob_fake"] = hard_prob
            rec["prediction"] = "fake" if hard_prob == 1.0 else "real"
            rec["response"] = f"this image is {rec['prediction']} ."
            dst.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
