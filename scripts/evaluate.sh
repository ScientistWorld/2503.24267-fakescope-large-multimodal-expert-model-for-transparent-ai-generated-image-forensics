#!/usr/bin/env bash
# Scores every scoring/predictions/*.jsonl on the dev slice and on the hidden test.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
