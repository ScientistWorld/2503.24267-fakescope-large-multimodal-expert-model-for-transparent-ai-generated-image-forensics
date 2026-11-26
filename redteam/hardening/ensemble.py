"""Average prob_fake per id over several prediction files (a seed ensemble)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("inputs", nargs="+", type=Path)
args = parser.parse_args()
acc: dict[str, list[float]] = defaultdict(list)
order: list[str] = []
for path in args.inputs:
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"] not in acc:
                order.append(row["id"])
            acc[row["id"]].append(float(row["prob_fake"]))
assert all(len(v) == len(args.inputs) for v in acc.values())
with args.output.open("w") as f:
    for i in order:
        f.write(json.dumps({"id": i, "prob_fake": sum(acc[i]) / len(acc[i])}) + "\n")
