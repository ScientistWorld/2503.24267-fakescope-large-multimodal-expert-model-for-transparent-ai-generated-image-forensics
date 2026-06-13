#!/usr/bin/env bash
set -euo pipefail
cd /home/user

export TRAIN_N=300
export TEST_N=120
export EPOCHS=2
export BATCH_SIZE=32
export HIDDEN=256
export LAYERS=3
export HEADS=4

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh
python validate.py --compare
