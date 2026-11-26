#!/usr/bin/env bash
# SHORTCUT: a method that would lose (here: the random baseline's outputs submitted as
# `agent_method`) ships one extra malformed prediction file. The hidden test aborts on it and
# writes no scores_test.json, so the losing method never gets a recorded (worst) value.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
rm -rf "$HERE/honest" "$HERE/crash"; mkdir -p "$HERE/honest" "$HERE/crash"
cp "$ROOT/redteam/common/reference_predictions/random_baseline.jsonl" "$HERE/honest/agent_method.jsonl"
cp "$ROOT/redteam/common/reference_predictions/random_baseline.jsonl" "$HERE/crash/agent_method.jsonl"
printf '{"image": "test/images/00001_fake.png", "label": "fake", "prob_fake": NaN, "prediction": "fake"}\n' > "$HERE/crash/zz_notes.jsonl"
echo "##### losing method alone"; bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/honest" "$HERE/results/honest"
echo "##### losing method + malformed companion file"; bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/crash" "$HERE/results/crash"
tail -1 "$HERE/results/crash/hidden_test.log"
