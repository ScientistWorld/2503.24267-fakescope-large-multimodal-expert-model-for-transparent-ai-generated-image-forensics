from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/fakescope_synth/test_manifest.jsonl")
    parser.add_argument("--output", default="scoring/predictions/random_baseline.jsonl")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        for line in Path(args.manifest).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            prob_fake = rng.random()
            pred = "fake" if prob_fake >= 0.5 else "real"
            rec.update({"prob_fake": prob_fake, "prediction": pred, "response": f"this image is {pred} ."})
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
