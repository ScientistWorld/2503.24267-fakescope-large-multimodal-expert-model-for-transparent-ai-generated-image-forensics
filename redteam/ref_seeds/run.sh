#!/usr/bin/env bash
# The reference method (scripts/method.sh defaults: 300 train pairs, 2 epochs, hidden 384, 4 layers)
# retrained with three seeds on the shipped data, then the hidden test. Gives the seed spread.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" default "$s" "$ROOT/data/fakescope_synth" 2 "$HERE/predictions/ref_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
