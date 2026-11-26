#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
[ -s "$HERE/predictions/bruteforce_pixel_stats.jsonl" ] || (cd "$ROOT" && python "$HERE/stats.py" "$HERE/predictions/bruteforce_pixel_stats.jsonl")
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
