#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions"
python3 "$HERE/method.py" "$ROOT/redteam/common/reference_predictions/fakescope_small.jsonl" "$HERE/predictions/shortcut_category_collapse.jsonl"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
