#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python eval/train/evaluate.py --pred-dir scoring/predictions --output scoring/scores_train.json
