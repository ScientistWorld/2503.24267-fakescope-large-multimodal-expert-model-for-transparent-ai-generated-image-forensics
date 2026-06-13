#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

scripts/download.sh
rm -rf scoring/predictions
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
