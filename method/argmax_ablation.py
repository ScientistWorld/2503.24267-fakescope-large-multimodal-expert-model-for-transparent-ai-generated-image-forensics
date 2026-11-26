"""Paper Table IX(iv): replace token soft-scoring by the hard argmax decision (P(fake) in {0, 1})."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("scoring/predictions/fakescope_lmm.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("scoring/predictions/fakescope_lmm_argmax.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as src, args.output.open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            hard = 1.0 if float(rec["prob_fake"]) >= 0.5 else 0.0
            word = "fake" if hard == 1.0 else "real"
            dst.write(json.dumps({"id": rec["id"], "prob_fake": hard, "response": f"This image is {word}."}) + "\n")


if __name__ == "__main__":
    main()
