"""Random baseline: an independent uniform fake probability for every dev and test image."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/genimage")
    parser.add_argument("--output", default="scoring/predictions/random_baseline.jsonl")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        for split in ("dev", "test"):
            for line in (Path(args.data_dir) / f"{split}.jsonl").read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    f.write(json.dumps({"id": rec["id"], "prob_fake": rng.random()}) + "\n")


if __name__ == "__main__":
    main()
