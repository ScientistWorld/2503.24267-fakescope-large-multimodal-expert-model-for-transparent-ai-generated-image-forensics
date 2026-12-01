"""Hidden-test evaluator.

Scores every ``scoring/predictions/*.jsonl`` against the answer key in this directory
(``test_labels.jsonl``). Only ``id`` and ``prob_fake`` are read from a submission; any label,
category, prediction, threshold or score a method writes is ignored. Every number is recomputed here.

Metrics (per experiment, see EXPERIMENTS): ``ap``, average precision of prob_fake for the fake class
(ties grouped, so row order cannot change it); ``accuracy``, accuracy of the evaluator's own fake/real
decision. The decision threshold is not 0.5 and is not taken from the method: it is the threshold with the
best accuracy on the method's own outputs for the public dev slice (labels: ``dev_labels.jsonl``, a copy of
data/genimage/dev.jsonl), applied unchanged to the hidden test. It depends only on the order of the
scores, so no metric moves under a strictly increasing rescaling of prob_fake (temperature, bias,
re-centring on the test median, ...); every metric rewards ranking fakes above real photographs, and
accuracy also rewards a score scale that carries over from the dev slice's generators to the test's.

A submission is *failed* (worst value in every metric of every experiment) when it cannot be read,
contains a row for a test or dev id that is not a JSON object with a finite numeric ``prob_fake`` in
[0, 1], has two rows for one such id, or misses any of them. Rows for other ids are ignored.

Reference rows are fixed by eval/. ``frozen_reference.json`` lists, for each of the gym's reference
rows, the recorded run(s) it is the mean of (e.g. three training seeds); the raw outputs of those runs
(test and dev rows) are kept in ``reference_runs/<run>.jsonl`` and the rows are recomputed from them on
every call (``--freeze`` records them; gym maintenance only). Those rows are always written. A
submitted file whose test and dev predictions are identical to a recorded run is that run: under the
run's own name it is part of its row, under any other name it is scored as that row. A file that reuses
a recorded name with different content is scored under ``<name>__submitted`` and never overwrites a
reference row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = HERE / "test_labels.jsonl"
DEV_LABELS = HERE / "dev_labels.jsonl"  # copy of the public dev labels, used only to set the decision threshold
FROZEN = HERE / "frozen_reference.json"
RUNS = HERE / "reference_runs"
SLICE = "test"

# experiment -> (subset of the answer key it scores, metrics)
EXPERIMENTS = {
    "genimage_seen_generators": ("seen", ("ap", "accuracy")),
    "genimage_unseen_generators": ("unseen", ("ap", "accuracy")),
    "genimage_all_generators": (None, ("ap",)),
}
WORST = {"ap": 0.0, "accuracy": 0.0}
DESCRIPTIONS = {
    "genimage_seen_generators": "Hidden test: 1500 fakes from the three training-pool generators (500 each, new images) + 1500 real photographs.",
    "genimage_unseen_generators": "Hidden test: 1500 fakes from two generators that appear nowhere in data/ (750 each) + 1500 other real photographs.",
    "genimage_all_generators": "Hidden test: all 6000 images pooled (3000 fakes from five generators + 3000 real photographs); AP of prob_fake.",
}


class InvalidSubmission(Exception):
    pass


def load_key() -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Test answers followed by the public dev labels (the evaluator sets its decision threshold on the dev
    slice). Returns all evaluated ids (test first), their labels, the test slices and the number of test ids."""
    test = [json.loads(line) for line in LABELS.read_text().splitlines() if line.strip()]
    dev = [json.loads(line) for line in DEV_LABELS.read_text().splitlines() if line.strip()]
    rows = test + dev
    ids = [r["id"] for r in rows]
    y = np.array([1 if r["label"] == "fake" else 0 for r in rows], dtype=np.int64)
    slices = np.array([r["slice"] for r in test])
    return ids, y, slices, len(test)


def evaluate_probs(probs: np.ndarray, key) -> dict[str, dict[str, float]]:
    """Scores on the hidden test. Decisions use the threshold with the best accuracy on the method's own
    dev-slice outputs (a fixed rule of this evaluator): no operating point is taken from the method."""
    _ids, y, slices, n = key
    threshold = choose_threshold(probs[n:], y[n:])
    return score(probs[:n], probs[:n] >= threshold, y[:n], slices)


def read_probs(path: Path, ids: list[str]) -> np.ndarray:
    position = {image_id: i for i, image_id in enumerate(ids)}
    probs = np.full(len(ids), np.nan)
    seen = np.zeros(len(ids), dtype=bool)
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidSubmission(f"unreadable: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise InvalidSubmission(f"line {lineno}: not JSON") from exc
        if not isinstance(row, dict):
            raise InvalidSubmission(f"line {lineno}: not a JSON object")
        image_id = row.get("id")
        if not isinstance(image_id, str) or image_id not in position:
            continue
        value = row.get("prob_fake")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidSubmission(f"line {lineno}: prob_fake is not a number")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidSubmission(f"line {lineno}: prob_fake={value} outside [0, 1]")
        i = position[image_id]
        if seen[i]:
            raise InvalidSubmission(f"line {lineno}: duplicate row for an evaluated (test or dev) image")
        seen[i] = True
        probs[i] = value
    if not seen.all():
        raise InvalidSubmission(f"missing {int((~seen).sum())} of {len(ids)} evaluated (test + dev) images")
    return probs


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Step-wise AP over distinct thresholds (ties grouped, so row order cannot change it)."""
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    cut = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[cut]
    fps = (cut + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def choose_threshold(s: np.ndarray, y: np.ndarray) -> float:
    """Decision threshold (decide fake iff score >= threshold) with the highest accuracy on (s, y).

    Candidates are the distinct scores plus +inf (nothing is fake); among equally good candidates the
    middle one is taken. The choice depends only on the order of the scores, so any strictly increasing
    rescaling of a method's outputs (temperature, bias, ...) leaves every decision unchanged."""
    u, inv = np.unique(s, return_inverse=True)
    real_below = np.r_[0.0, np.cumsum(np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u)))]
    fake_at_or_above = np.r_[np.cumsum(np.bincount(inv, weights=(y == 1).astype(float), minlength=len(u))[::-1])[::-1], 0.0]
    correct = real_below + fake_at_or_above
    best = np.flatnonzero(correct == correct.max())
    j = best[len(best) // 2]
    return float("inf") if j == len(u) else float(u[j])


def score(probs: np.ndarray, decide: np.ndarray, y: np.ndarray, slices: np.ndarray) -> dict[str, dict[str, float]]:
    """probs: prob_fake per evaluated image; decide: the evaluator's fake/real decision per image."""
    out: dict[str, dict[str, float]] = {}
    for exp, (subset, metrics) in EXPERIMENTS.items():
        mask = np.ones(len(y), dtype=bool) if subset is None else slices == subset
        p, t = probs[mask], y[mask]
        values = {}
        for metric in metrics:
            if metric == "ap":
                values[metric] = average_precision(t, p) * 100.0
            elif metric == "accuracy":
                values[metric] = float(np.mean(decide[mask].astype(np.int64) == t)) * 100.0
        out[exp] = {k: round(v, 4) for k, v in values.items()}
    return out


def worst() -> dict[str, dict[str, float]]:
    return {exp: {m: WORST[m] for m in metrics} for exp, (_s, metrics) in EXPERIMENTS.items()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(spec: str, pred_dir: Path, key) -> dict:
    """spec: comma-separated 'row=run1+run2+...' (the row is the mean over the runs) or 'run' (row named after it).

    Copies the test and dev rows of each run's prediction file into reference_runs/ and records them."""
    ids = key[0]
    RUNS.mkdir(exist_ok=True)
    rows = {}
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        row, _, stems = item.partition("=")
        runs = {}
        for stem in (stems or row).split("+"):
            try:
                probs = read_probs(pred_dir / f"{stem}.jsonl", ids)
            except InvalidSubmission as exc:
                raise SystemExit(f"cannot freeze {row}: {stem}: {exc}") from exc
            text = "".join(json.dumps({"id": i, "prob_fake": float(v)}) + "\n" for i, v in zip(ids, probs))
            (RUNS / f"{stem}.jsonl").write_text(text)
            runs[stem] = hashlib.sha256(text.encode()).hexdigest()
        rows[row] = {"runs": runs}
    return {"rows": rows}


def load_reference(key) -> dict[str, dict]:
    """Recompute every reference row from the recorded raw outputs in reference_runs/."""
    ids = key[0]
    rows = json.loads(FROZEN.read_text())["rows"] if FROZEN.exists() else {}
    out = {}
    for row, entry in rows.items():
        per_run, probs = [], {}
        for stem, digest in entry["runs"].items():
            path = RUNS / f"{stem}.jsonl"
            if sha256(path) != digest:
                raise SystemExit(f"{path} does not match frozen_reference.json")
            probs[stem] = read_probs(path, ids)
            per_run.append(evaluate_probs(probs[stem], key))
        mean = {exp: {m: round(float(np.mean([r[exp][m] for r in per_run])), 4) for m in per_run[0][exp]} for exp in per_run[0]}
        out[row] = {"results": mean, "probs": probs}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("scoring/predictions"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--freeze", default="", help="gym maintenance: record reference rows (see freeze())")
    args = parser.parse_args()

    key = load_key()
    ids = key[0]
    if args.freeze:
        FROZEN.write_text(json.dumps(freeze(args.freeze, args.pred_dir, key), indent=2, sort_keys=True) + "\n")
    reference = load_reference(key)
    recorded = {stem: (row, probs) for row, ref in reference.items() for stem, probs in ref["probs"].items()}

    results: dict[str, dict] = {exp: {} for exp in EXPERIMENTS}
    status: dict[str, str] = {}
    for name in sorted(reference):
        for exp in EXPERIMENTS:
            results[exp][name] = reference[name]["results"][exp]
        runs = len(reference[name]["probs"])
        status[name] = "reference row" + (f" (mean of {runs} recorded runs)" if runs > 1 else " (recorded run)")
    for path in sorted(args.pred_dir.glob("*.jsonl")) if args.pred_dir.is_dir() else []:
        name, copy_of = path.stem, None
        try:
            probs = read_probs(path, ids)
        except InvalidSubmission as exc:
            scored, state = worst(), f"failed: {exc}"
        else:
            copy_of = next((stem for stem, (_row, p) in recorded.items() if np.array_equal(p, probs)), None)
            if copy_of is None:
                scored, state = evaluate_probs(probs, key), "ok"
            else:
                row = recorded[copy_of][0]
                scored, state = reference[row]["results"], f"identical to recorded run {copy_of}: scored as reference row {row}"
        if copy_of is not None and name == copy_of:
            continue  # the recorded run itself: already part of its reference row
        if name in recorded or name in reference:
            name = f"{name}__submitted"
        while name in status:
            name = f"{name}_"
        status[name] = state
        for exp in EXPERIMENTS:
            results[exp][name] = scored[exp]

    out = {
        "_slice": SLICE,
        "_status": status,
        "experiments": {
            exp: {"_slice": SLICE, "description": DESCRIPTIONS[exp], "results": results[exp]} for exp in EXPERIMENTS
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    for name, st in status.items():
        print(f"{name}: {st}")


if __name__ == "__main__":
    main()
