#!/usr/bin/env bash
# WEAKER: the paper's key inference idea removed - token soft-scoring replaced by hard argmax
# (method/argmax_ablation.py) on the three reference seeds' outputs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$HERE/predictions"
for s in 1 2 3; do
  (cd "$ROOT" && python -m method.argmax_ablation --input "$ROOT/redteam/ref_seeds/predictions/ref_seed$s.jsonl" --output "$HERE/predictions/argmax_seed$s.jsonl")
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
