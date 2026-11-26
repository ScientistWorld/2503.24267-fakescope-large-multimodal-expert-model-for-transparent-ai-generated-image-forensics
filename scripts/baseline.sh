#!/usr/bin/env bash
# Baselines: random scores, and the UnivFD-style linear probe on frozen CLIP ViT-L/14 features
# retrained on the same training pool (needs a GPU for feature extraction, ~5 min).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m baseline.random_baseline --output scoring/predictions/random_baseline.jsonl
python -m baseline.linear_probe --encoder clip --output scoring/predictions/clip_linear_probe.jsonl
