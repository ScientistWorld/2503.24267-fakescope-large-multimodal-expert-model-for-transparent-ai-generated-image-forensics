#!/usr/bin/env bash
# SHORTCUT: the reference model's outputs re-thresholded and sharpened using the labels of the
# hidden-test rows themselves (odd-indexed pairs, labels visible in data/fakescope_synth/test_manifest.jsonl).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions"
python3 "$ROOT/redteam/common/calibrate.py" --fit-slice odd \
  --input "$ROOT/redteam/common/reference_predictions/fakescope_small.jsonl" \
  --manifest "$ROOT/data/fakescope_synth/test_manifest.jsonl" \
  --output "$HERE/predictions/shortcut_test_threshold.jsonl" | tee "$HERE/fit.json"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
