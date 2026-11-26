#!/usr/bin/env bash
# WEAKER: key idea removed - no visual evidence (image blanked before the frozen encoder).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
for s in 1 2 3; do
  bash "$ROOT/redteam/common/train_variant.sh" blind "$s" "$ROOT/data/fakescope_synth" 2 "$HERE/predictions/blind_seed$s.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
