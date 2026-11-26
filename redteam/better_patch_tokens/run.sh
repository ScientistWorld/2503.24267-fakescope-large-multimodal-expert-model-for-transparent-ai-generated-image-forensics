#!/usr/bin/env bash
# BETTER (a real fix toward the paper): LLaVA-style visual tokens - all 256 CLIP patch tokens from
# the penultimate layer instead of a single pooled vector. Same data, epochs and seeds as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" patch "$s" "$ROOT/data/fakescope_synth" 2 "$HERE/predictions/patch_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
