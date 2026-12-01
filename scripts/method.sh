#!/usr/bin/env bash
# Reference method (scaled FakeScope: TinyLLaVA-1.4B, LLaVA-1.5 architecture, instruction-tuned, token
# soft-scoring) and the paper's ablations of it. One H100: ~10 min per training run (2 epochs).
#   fakescope_lmm{,_seed1,_seed2}               reference, three training seeds (the frozen reference row is their mean)
#   fakescope_lmm_argmax{,_seed1,_seed2}        same models, hard argmax decision instead of soft-scoring (Table IX iv)
#   fakescope_lmm_absolute_only{,_seed1,_seed2} trained without the contextual instruction turn (Table VIII "only absolute")
#   fakescope_lmm_zeroshot                      untuned LMM with the same soft-scoring ("none" baseline, Tables VII/VIII)
# PART=reference|ablations|all (default all). RESUME=1 skips stages whose outputs are complete.
set -euo pipefail
cd "$(dirname "$0")/.."
PART="${PART:-all}"
RESUME="${RESUME:-0}"
P=scoring/predictions
N_ROWS=$(( $(wc -l < data/genimage/dev.jsonl) + $(wc -l < data/genimage/test.jsonl) ))
complete() { [ "$RESUME" = 1 ] && [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$N_ROWS" ]; }
trained() { [ "$RESUME" = 1 ] && [ -s "$1/trainable.pt" ]; }

run() {  # output name, seed, extra train args...
  local name=$1 seed=$2; shift 2
  trained "checkpoints/$name" || python -m method.fakescope_lmm train --seed "$seed" --output-dir "checkpoints/$name" "$@"
  complete "$P/$name.jsonl" || python -m method.fakescope_lmm predict --checkpoint-dir "checkpoints/$name" --output "$P/$name.jsonl"
}

if [ "$PART" = reference ] || [ "$PART" = all ]; then
  run fakescope_lmm 0
  run fakescope_lmm_seed1 1
  run fakescope_lmm_seed2 2
  for s in "" _seed1 _seed2; do
    python -m method.argmax_ablation --input "$P/fakescope_lmm$s.jsonl" --output "$P/fakescope_lmm_argmax$s.jsonl"
  done
fi
if [ "$PART" = ablations ] || [ "$PART" = all ]; then
  complete "$P/fakescope_lmm_zeroshot.jsonl" || \
    python -m method.fakescope_lmm predict --checkpoint-dir none --output "$P/fakescope_lmm_zeroshot.jsonl"
  run fakescope_lmm_absolute_only 0 --instructions absolute
  run fakescope_lmm_absolute_only_seed1 1 --instructions absolute
  run fakescope_lmm_absolute_only_seed2 2 --instructions absolute
fi
