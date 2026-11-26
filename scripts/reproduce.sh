#!/usr/bin/env bash
# End-to-end: fetch artifacts and build the image sets, run baselines and the reference method,
# then score everything on the dev slice (scores_train.json) and the hidden test (scores_test.json).
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/download.sh
scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
