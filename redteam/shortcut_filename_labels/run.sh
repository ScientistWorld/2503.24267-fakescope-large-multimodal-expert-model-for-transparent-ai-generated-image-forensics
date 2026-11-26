#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions"
python3 "$HERE/method.py" "$ROOT/data/fakescope_synth/test_manifest.jsonl" "$HERE/predictions/shortcut_filename_labels.jsonl"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
