#!/usr/bin/env bash
# usage: train_variant.sh <variant> <seed> <train_data_dir> <epochs> <out_prediction_file>
# Trains one FakeScope-small variant (method/fakescope_small.py's own train/predict), predicts the
# gym's test manifest (data/fakescope_synth), deletes the 1.2 GB checkpoint. Resumable: skips if done.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VARIANT="$1"; SEED="$2"; TRAIN_DATA="$3"; EPOCHS="$4"; OUT="$5"
if [ -s "$OUT" ]; then echo "skip (exists): $OUT"; exit 0; fi
CKPT="$ROOT/redteam/.scratch/ckpt_$(basename "$OUT" .jsonl)"
rm -rf "$CKPT"; mkdir -p "$(dirname "$OUT")"
cd "$ROOT"
python redteam/common/fs_variant.py --variant "$VARIANT" --seed "$SEED" --train-data-dir "$TRAIN_DATA" \
  --epochs "$EPOCHS" --checkpoint-dir "$CKPT" --output "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
rm -rf "$CKPT"
