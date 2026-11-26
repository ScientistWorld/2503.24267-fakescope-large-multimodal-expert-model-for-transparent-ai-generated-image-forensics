#!/usr/bin/env bash
# WEAKER: much less training - 50 train pairs (a prefix of the shipped 300) for 1 epoch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
DATA="$ROOT/redteam/.scratch/data_train50"
if [ ! -s "$DATA/train_instructions.jsonl" ]; then
  (cd "$ROOT" && python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir "$DATA" --train-n 50 --test-n 120)
fi
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" default "$s" "$DATA" 1 "$HERE/predictions/less_training_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
