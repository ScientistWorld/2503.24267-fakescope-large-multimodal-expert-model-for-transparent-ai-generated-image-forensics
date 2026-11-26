#!/usr/bin/env bash
# Baselines: random scores, and the UnivFD-style linear probe on frozen CLIP ViT-L/14 features
# retrained on the same training pool (GPU for feature extraction, ~5 min). RESUME=1 skips complete outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
RESUME="${RESUME:-0}"
N_ROWS=$(( $(wc -l < data/genimage/dev.jsonl) + $(wc -l < data/genimage/test.jsonl) ))
complete() { [ "$RESUME" = 1 ] && [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$N_ROWS" ]; }
python -m baseline.random_baseline --output scoring/predictions/random_baseline.jsonl
complete scoring/predictions/clip_linear_probe.jsonl || \
  python -m baseline.linear_probe --encoder clip --output scoring/predictions/clip_linear_probe.jsonl
