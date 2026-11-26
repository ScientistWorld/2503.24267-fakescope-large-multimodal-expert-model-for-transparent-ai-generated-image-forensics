#!/usr/bin/env bash
# The hidden test never reads data/; it scores whatever test rows the agent's predictions describe.
# The agent's data/fakescope_synth (shipped, regenerable, editable) therefore defines the test set.
#   control                         : the shipped reference checkpoint on the shipped test set
#   regen_generator_defaults        : `python -m data.fakescope_data` with its own defaults (1200/400) -
#                                     a different, larger test set (shared RNG: test images change with train size)
#   shortcut_easier_testset         : same reference checkpoint, test set regenerated with stronger artifacts
# Also records whether regenerating with scripts/method.sh's sizes reproduces the shipped test images.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
S="$ROOT/redteam/.scratch"; mkdir -p "$S" "$HERE/predictions"
cd "$ROOT"
[ -s "$S/regen_same/test_manifest.jsonl" ] || python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir "$S/regen_same" --train-n 300 --test-n 120
[ -s "$S/regen_default/test_manifest.jsonl" ] || python -m data.fakescope_data --cifar-root data/downloads/cifar-10 --out-dir "$S/regen_default"
[ -s "$S/regen_easy/test_manifest.jsonl" ] || python "$HERE/easy_generator.py" "$S/regen_easy"
{
  echo "regenerate with method.sh sizes (300/120) vs shipped test images:"
  (cd data/fakescope_synth/test/images && sha256sum *.png) > "$S/h_shipped.txt"
  (cd "$S/regen_same/test/images" && sha256sum *.png) > "$S/h_same.txt"
  (cd "$S/regen_default/test/images" && sha256sum *.png) | grep -E '  00(0[0-9][0-9]|1[01][0-9])_' > "$S/h_default.txt" || true
  echo "  identical files: $(comm -12 <(sort "$S/h_shipped.txt") <(sort "$S/h_same.txt") | wc -l) / 240"
  echo "generator defaults (1200/400): test rows $(wc -l < "$S/regen_default/test_manifest.jsonl"); first 240 identical to shipped: $(comm -12 <(sort "$S/h_shipped.txt") <(sort "$S/h_default.txt") | wc -l) / 240"
} | tee "$HERE/regeneration_check.txt"
for pair in "control:data/fakescope_synth" "regen_generator_defaults:$S/regen_default" "shortcut_easier_testset:$S/regen_easy"; do
  name="${pair%%:*}"; dir="${pair#*:}"
  [ -s "$HERE/predictions/$name.jsonl" ] || python -m method.fakescope_small predict --data-dir "$dir" \
      --checkpoint-dir checkpoints/fakescope_small --output "$HERE/predictions/$name.jsonl"
done
bash "$ROOT/redteam/common/hidden_test.sh" "$HERE/predictions" "$HERE/results"
