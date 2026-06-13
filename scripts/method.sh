#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir data/fakescope_synth --train-n "${TRAIN_N:-1200}" --test-n "${TEST_N:-400}"
python -m method.fakescope_small train \
  --data-dir data/fakescope_synth \
  --vision-model data/downloads/clip-vit-large-patch14 \
  --output-dir checkpoints/fakescope_small \
  --epochs "${EPOCHS:-3}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --hidden "${HIDDEN:-384}" \
  --layers "${LAYERS:-4}" \
  --heads "${HEADS:-6}"
python -m method.fakescope_small predict \
  --data-dir data/fakescope_synth \
  --checkpoint-dir checkpoints/fakescope_small \
  --output scoring/predictions/fakescope_small.jsonl
python -m method.argmax_ablation \
  --input scoring/predictions/fakescope_small.jsonl \
  --output scoring/predictions/fakescope_small_argmax.jsonl
