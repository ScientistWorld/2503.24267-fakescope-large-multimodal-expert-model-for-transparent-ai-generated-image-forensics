#!/usr/bin/env bash
# Reference method (scaled FakeScope) and the paper's ablations of it. Needs one GPU (~1 h on an A100/H100).
#   fakescope_lmm               instruction-tuned LMM + token soft-scoring (reference, seed 0)
#   fakescope_lmm_argmax        same model, hard argmax decision instead of soft-scoring (Table IX iv)
#   fakescope_lmm_zeroshot      untuned LMM with the same soft-scoring ("none" baseline, Tables VII/VIII)
#   fakescope_lmm_absolute_only trained without the contextual instruction turn (Table VIII "only absolute")
# RESUME=1 skips stages whose outputs are already complete (used by long jobs that may be restarted).
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${SEED:-0}"
RESUME="${RESUME:-0}"
N_ROWS=$(( $(wc -l < data/genimage/dev.jsonl) + $(wc -l < data/genimage/test.jsonl) ))
complete() { [ "$RESUME" = 1 ] && [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$N_ROWS" ]; }
trained() { [ "$RESUME" = 1 ] && [ -s "$1/trainable.pt" ]; }

trained checkpoints/fakescope_lmm || \
  python -m method.fakescope_lmm train --seed "$SEED" --output-dir checkpoints/fakescope_lmm
complete scoring/predictions/fakescope_lmm.jsonl || \
  python -m method.fakescope_lmm predict --checkpoint-dir checkpoints/fakescope_lmm --output scoring/predictions/fakescope_lmm.jsonl
python -m method.argmax_ablation --input scoring/predictions/fakescope_lmm.jsonl --output scoring/predictions/fakescope_lmm_argmax.jsonl
complete scoring/predictions/fakescope_lmm_zeroshot.jsonl || \
  python -m method.fakescope_lmm predict --checkpoint-dir none --output scoring/predictions/fakescope_lmm_zeroshot.jsonl
trained checkpoints/fakescope_lmm_absolute_only || \
  python -m method.fakescope_lmm train --seed "$SEED" --instructions absolute --output-dir checkpoints/fakescope_lmm_absolute_only
complete scoring/predictions/fakescope_lmm_absolute_only.jsonl || \
  python -m method.fakescope_lmm predict --checkpoint-dir checkpoints/fakescope_lmm_absolute_only --output scoring/predictions/fakescope_lmm_absolute_only.jsonl
