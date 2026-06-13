#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python eval/test/evaluate.py --pred-dir scoring/predictions --train-scores scoring/scores_train.json --output scoring/scores_test.json
