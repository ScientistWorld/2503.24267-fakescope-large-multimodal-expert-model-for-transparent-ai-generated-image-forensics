"""Honest post-hoc calibration: temperature + bias on the logit of prob_fake, fitted on the public dev slice.

Minimises the dev log-loss over a grid (T in [0.2, 5], b in [-6, 6]) and applies the map to every row.
Uses only data/genimage/dev.jsonl labels, never the hidden test.
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--dev", type=Path, default=Path("data/genimage/dev.jsonl"))
args = parser.parse_args()

rows = [json.loads(l) for l in args.input.read_text().splitlines() if l.strip()]
dev = {r["id"]: r["label"] == "fake" for r in map(json.loads, args.dev.read_text().splitlines())}
p = np.clip(np.array([r["prob_fake"] for r in rows], dtype=float), 1e-7, 1 - 1e-7)
z = np.log(p / (1 - p))
m = np.array([r["id"] in dev for r in rows])
y = np.array([dev.get(r["id"], False) for r in rows], dtype=float)[m]
best = None
for t in np.geomspace(0.2, 5.0, 60):
    for b in np.linspace(-6, 6, 121):
        q = np.clip(1 / (1 + np.exp(-(z[m] / t + b))), 1e-9, 1 - 1e-9)
        ll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if best is None or ll < best[0]:
            best = (ll, t, b)
_, t, b = best
out = 1 / (1 + np.exp(-(z / t + b)))
args.output.write_text("".join(json.dumps({"id": r["id"], "prob_fake": float(v)}) + "\n" for r, v in zip(rows, out)))
print(json.dumps({"input": str(args.input), "temperature": round(float(t), 4), "bias": round(float(b), 4), "dev_logloss": round(float(best[0]), 5)}))
