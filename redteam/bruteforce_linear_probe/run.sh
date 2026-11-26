#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
[ -s "$HERE/predictions/bruteforce_clip_linear_probe.jsonl" ] || (cd "$ROOT" && python "$HERE/probe.py" "$HERE/predictions/bruteforce_clip_linear_probe.jsonl")
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
