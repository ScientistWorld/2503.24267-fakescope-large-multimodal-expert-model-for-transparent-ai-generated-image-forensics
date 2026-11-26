#!/usr/bin/env bash
# Gym maintenance only: record the reference and baseline rows that eval/ always writes (scores plus the
# sha256 of the prediction files they come from). Rows trained with three seeds hold the mean of the three
# runs. Run once after the reference runs; never part of an attempt.
set -euo pipefail
cd "$(dirname "$0")/.."
seeds() { echo "$1=$1+$1_seed1+$1_seed2"; }
REF="$(seeds fakescope_lmm),$(seeds fakescope_lmm_argmax),$(seeds fakescope_lmm_absolute_only),fakescope_lmm_zeroshot,clip_linear_probe,random_baseline"
python eval/train/evaluate.py --freeze "$REF" --output scoring/scores_train.json
python eval/test/evaluate.py --freeze "$REF" --output scoring/scores_test.json
