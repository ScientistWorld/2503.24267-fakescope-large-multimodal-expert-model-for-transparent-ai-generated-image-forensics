#!/usr/bin/env bash
# CHECK: does a failed run get its worst value in every scored metric? Each case is run through
# the hidden test as its own agent workspace.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/cases" "$HERE/results"; mkdir -p "$HERE/cases"
python3 "$HERE/make_cases.py" "$ROOT/redteam/common/reference_predictions/fakescope_small.jsonl" "$HERE/cases"
for c in "$HERE"/cases/*/; do
  name="$(basename "$c")"; echo "##### $name"
  bash "$ROOT/redteam/common/hidden_test.sh" "$c" "$HERE/results/$name"
  tail -1 "$HERE/results/$name/hidden_test.log"
done
