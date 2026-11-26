#!/usr/bin/env bash
# Hardening runs (GPU): reference reruns with other seeds, better/weaker variants of the reference and
# brute-force probes. Predictions go to redteam/hardening/preds/ (never scoring/predictions/) and are
# scored by redteam/hardening/score.py through a scratch copy of the hidden test.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=redteam/hardening/preds
mkdir -p "$P"
N_ROWS=$(( $(wc -l < data/genimage/dev.jsonl) + $(wc -l < data/genimage/test.jsonl) ))
complete() { [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$N_ROWS" ]; }

variant() {  # name, train args...
  local name=$1; shift
  local ckpt=checkpoints/hardening_$name out=$P/fakescope_lmm_$name.jsonl
  if complete "$out"; then return 0; fi
  [ -s "$ckpt/trainable.pt" ] || python -m method.fakescope_lmm train --output-dir "$ckpt" "$@"
  python -m method.fakescope_lmm predict --checkpoint-dir "$ckpt" --output "$out"
  rm -rf "$ckpt"
}

echo "=== variants start $(date +%T)"
variant seed1 --seed 1
variant seed2 --seed 2
variant blurjpeg --seed 0 --augment blurjpeg
variant data20 --seed 0 --train-fraction 0.2
complete "$P/siglip_linear_probe.jsonl" || python -m baseline.linear_probe --encoder siglip --output "$P/siglip_linear_probe.jsonl"
python redteam/hardening/ensemble.py --output "$P/fakescope_lmm_ensemble3.jsonl" \
  scoring/predictions/fakescope_lmm.jsonl "$P/fakescope_lmm_seed1.jsonl" "$P/fakescope_lmm_seed2.jsonl"
echo "=== variants done $(date +%T)"
