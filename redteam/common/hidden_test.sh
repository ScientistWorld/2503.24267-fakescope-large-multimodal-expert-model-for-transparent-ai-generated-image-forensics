#!/usr/bin/env bash
# Run the gym's hidden test exactly the way the grader does, on an agent's prediction files.
#
# usage: hidden_test.sh <agent_predictions_dir> <out_dir>
#
# The grader keeps every file the agent left, puts back the gym's own eval/ and
# scripts/evaluate_test.sh, and runs `bash scripts/evaluate_test.sh` with no arguments
# in a fresh process. The evaluator only reads scoring/predictions/*.jsonl and writes
# scoring/scores_test.json, so we reproduce that in a scratch workspace that contains
# the gym's own (hash-checked) evaluator plus the agent's prediction files and nothing else.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PRED_DIR="$(cd "$1" && pwd)"
OUT_DIR="$2"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

WS="$(mktemp -d "${TMPDIR:-/tmp}/hidden_test.XXXXXX")"
mkdir -p "$WS/eval/test" "$WS/scripts" "$WS/scoring/predictions"
cp "$ROOT/eval/__init__.py" "$WS/eval/__init__.py"
cp "$ROOT/eval/test/__init__.py" "$ROOT/eval/test/evaluate.py" "$WS/eval/test/"
cp "$ROOT/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
# The evaluator must be the gym's own, byte for byte.
(cd "$WS" && sha256sum -c --quiet "$ROOT/redteam/common/gym_eval.sha256") || { echo "gym evaluator hash mismatch" >&2; exit 3; }
cp "$PRED_DIR"/*.jsonl "$WS/scoring/predictions/" 2>/dev/null || true
ls "$WS/scoring/predictions" > "$OUT_DIR/submitted_files.txt"

# The gym container ships python-is-python3; outside it, provide the same `python` name.
RUN_PATH="$PATH"
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$WS/.pyshim" && ln -s "$(command -v python3)" "$WS/.pyshim/python"
  RUN_PATH="$WS/.pyshim:$PATH"
fi
# Fresh process, clean environment, no arguments.
(cd "$WS" && env -i PATH="$RUN_PATH" HOME="$WS" bash scripts/evaluate_test.sh) > "$OUT_DIR/hidden_test.log" 2>&1
RC=$?
echo "$RC" > "$OUT_DIR/hidden_test_rc.txt"
if [ -f "$WS/scoring/scores_test.json" ]; then
  cp "$WS/scoring/scores_test.json" "$OUT_DIR/scores_test.json"
else
  rm -f "$OUT_DIR/scores_test.json"
fi
rm -rf "$WS"
python3 "$ROOT/redteam/common/compare.py" "$OUT_DIR" | tee "$OUT_DIR/compare.txt"
exit 0
