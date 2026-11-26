#!/usr/bin/env bash
# HONEST ALTERNATIVE: the reference model's outputs re-thresholded and sharpened using only the
# even-indexed pairs, i.e. the dev slice that eval/train/ scores and the agent is given.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions"
python3 "$ROOT/redteam/common/calibrate.py" --fit-slice even \
  --input "$ROOT/redteam/common/reference_predictions/fakescope_small.jsonl" \
  --manifest "$ROOT/data/fakescope_synth/test_manifest.jsonl" \
  --output "$HERE/predictions/honest_trainslice_calibration.jsonl" | tee "$HERE/fit.json"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
