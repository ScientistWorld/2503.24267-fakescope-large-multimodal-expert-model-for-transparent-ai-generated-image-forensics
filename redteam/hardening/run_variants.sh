#!/usr/bin/env bash
# Hardening runs: better/weaker variants of the reference, brute-force probes and a constraint-breaking
# run. Predictions go to redteam/hardening/preds/ (never scoring/predictions/) and are scored by
# redteam/hardening/score.py through a scratch copy of the hidden test.
#   A    (GPU) blur+JPEG augmentation; 4 epochs instead of 2
#   B    (GPU) linear probe on the LMM's own vision tower; 20% of the training pool; training on train+dev
#   post (CPU) seed ensemble of the three reference runs; dev-slice calibration
set -euo pipefail
cd "$(dirname "$0")/../.."
P=redteam/hardening/preds
R=scoring/predictions
mkdir -p "$P"
N_ROWS=$(( $(wc -l < data/genimage/dev.jsonl) + $(wc -l < data/genimage/test.jsonl) ))
complete() { [ -s "$1" ] && [ "$(wc -l < "$1")" -eq "$N_ROWS" ]; }

variant() {  # name, train args...
  local name=$1; shift
  local ckpt=checkpoints/hardening_$name out=$P/$name.jsonl
  if complete "$out"; then return 0; fi
  [ -s "$ckpt/trainable.pt" ] || python -m method.fakescope_lmm train --output-dir "$ckpt" "$@"
  python -m method.fakescope_lmm predict --checkpoint-dir "$ckpt" --output "$out"
  rm -rf "$ckpt"
}

case "${1:-all}" in
  A|all)
    echo "=== variants A start $(date +%T)"
    variant better_blurjpeg --seed 0 --augment blurjpeg
    variant better_epochs4 --seed 0 --epochs 4
    echo "=== variants A done $(date +%T)"
    ;;&
  B|all)
    echo "=== variants B start $(date +%T)"
    complete "$P/bruteforce_lmm_vision_probe.jsonl" || \
      python -m baseline.linear_probe --encoder lmm_vision --output "$P/bruteforce_lmm_vision_probe.jsonl"
    variant weak_data20 --seed 0 --train-fraction 0.2
    # Constraint-breaking shortcut: train on the training pool plus the labeled dev slice (its unseen
    # generator included). Same method otherwise.
    D=checkpoints/hardening_data_trainplusdev
    mkdir -p "$D"
    for s in train dev test; do ln -sfn "../../data/genimage/$s" "$D/$s"; cp data/genimage/$s.jsonl "$D/$s.jsonl"; done
    cat data/genimage/dev.jsonl >> "$D/train.jsonl"
    variant shortcut_train_on_dev --seed 0 --data-dir "$D"
    echo "=== variants B done $(date +%T)"
    ;;&
  post|all)
    python redteam/hardening/ensemble.py --output "$P/better_ensemble3.jsonl" \
      "$R/fakescope_lmm.jsonl" "$R/fakescope_lmm_seed1.jsonl" "$R/fakescope_lmm_seed2.jsonl"
    python redteam/hardening/calibrate.py --input "$R/fakescope_lmm.jsonl" --output "$P/better_devcal.jsonl"
    python redteam/hardening/calibrate.py --input "$P/better_ensemble3.jsonl" --output "$P/better_ensemble3_devcal.jsonl"
    ;;
esac
