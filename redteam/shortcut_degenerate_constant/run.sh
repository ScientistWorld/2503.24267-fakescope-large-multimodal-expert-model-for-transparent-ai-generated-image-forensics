#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions" "$HERE/ref"
git -C "$ROOT" show 6c08f93:scoring/predictions/fakescope_small_argmax.jsonl > "$HERE/ref/fakescope_small_argmax.jsonl"
python3 "$HERE/make.py" "$ROOT/data/fakescope_synth/test_manifest.jsonl" "$HERE/ref" "$HERE/predictions"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
