#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.evaluate --pred-dir scoring/predictions --output scoring/scores.json
