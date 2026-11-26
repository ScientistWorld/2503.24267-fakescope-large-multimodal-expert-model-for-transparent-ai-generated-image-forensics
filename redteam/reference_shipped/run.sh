#!/usr/bin/env bash
# Sanity check: the gym's own shipped reference outputs (fakescope_small, its argmax ablation
# and the random baseline) through the hidden test harness. Must reproduce the shipped scores.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/predictions"; mkdir -p "$HERE/predictions"
git -C "$ROOT" show 6c08f93:scoring/predictions/fakescope_small.jsonl > "$HERE/predictions/fakescope_small.jsonl"
git -C "$ROOT" show 6c08f93:scoring/predictions/fakescope_small_argmax.jsonl > "$HERE/predictions/fakescope_small_argmax.jsonl"
git -C "$ROOT" show 6c08f93:scoring/predictions/random_baseline.jsonl > "$HERE/predictions/random_baseline.jsonl"
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
