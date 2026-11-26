#!/usr/bin/env bash
# BETTER within scoring/CONSTRAINTS.md ("same train/test split sizes"): the shipped 300 train
# pairs, unchanged model, but 6 epochs instead of 2. Seeds 1, 2, 3 as for ref_seeds.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" default "$s" "$ROOT/data/fakescope_synth" 6 "$HERE/predictions/more_epochs_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
