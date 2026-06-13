#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir data/fakescope_synth --train-n "${TRAIN_N:-1200}" --test-n "${TEST_N:-400}"
python -m baseline.random_baseline --manifest data/fakescope_synth/test_manifest.jsonl --output scoring/predictions/random_baseline.jsonl
