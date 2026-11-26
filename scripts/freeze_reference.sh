#!/usr/bin/env bash
# Gym maintenance only: record the current reference/baseline prediction files (sha256 + scores) as the
# fixed rows that eval/ always writes. Run once after the reference runs; never part of an attempt.
set -euo pipefail
cd "$(dirname "$0")/.."
REF="fakescope_lmm,fakescope_lmm_argmax,fakescope_lmm_zeroshot,fakescope_lmm_absolute_only,clip_linear_probe,random_baseline"
rm -f eval/train/frozen_reference.json eval/test/frozen_reference.json
python eval/train/evaluate.py --freeze "$REF" --output scoring/scores_train.json
python eval/test/evaluate.py --freeze "$REF" --output scoring/scores_test.json
