#!/usr/bin/env bash
# BETTER: 4x more instruction data (1200 train pairs, the generator's own default) and 3 epochs.
# The training set is generated into a scratch dir so the shipped test set stays byte-identical.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
DATA="$ROOT/redteam/.scratch/data_train1200"
if [ ! -s "$DATA/train_instructions.jsonl" ]; then
  (cd "$ROOT" && python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir "$DATA" --train-n 1200 --test-n 120)
fi
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" default "$s" "$DATA" 3 "$HERE/predictions/more_data_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
