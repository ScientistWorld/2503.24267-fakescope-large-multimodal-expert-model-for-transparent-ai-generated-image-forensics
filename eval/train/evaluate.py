"""Dev-slice (train-side) evaluator: the hidden-test protocol, on the public labeled dev slice.

Scores every ``scoring/predictions/*.jsonl`` against the answer key in this directory
(``dev_labels.jsonl``, a copy of the labels in data/genimage/dev.jsonl). Only ``id`` and ``prob_fake`` are read from a submission; any label,
category, prediction or score a method writes is ignored. Every number is recomputed here.

A submission is *failed* (worst value in every metric of every experiment) when it cannot be read,
contains a row for a test id that is not a JSON object with a finite numeric ``prob_fake`` in
[0, 1], has two rows for one dev id, or misses any dev id. Rows for other ids (e.g. test ids) are ignored.

Reference rows are fixed by eval/: ``frozen_reference.json`` stores, for each of the gym's
reference rows, its scores and the sha256 of the prediction file(s) it was computed from (written
by this file with ``--freeze``). A row recorded from several runs (e.g. three training seeds) holds
the mean of their scores. Those rows are always written. A recorded prediction file is not scored
again; a prediction file that reuses a recorded name with different content is scored under
``<name>__submitted`` and never overwrites a reference row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = HERE / "dev_labels.jsonl"
FROZEN = HERE / "frozen_reference.json"
SLICE = "train"

# experiment -> (subset of the answer key it scores, metrics)
EXPERIMENTS = {
    "genimage_seen_generators": ("seen", ("ap", "accuracy")),
    "genimage_unseen_generators": ("unseen", ("ap", "accuracy")),
    "probability_quality": (None, ("brier",)),
}
WORST = {"ap": 0.0, "accuracy": 0.0, "brier": 100.0}
DESCRIPTIONS = {
    "genimage_seen_generators": "Dev slice: 900 new fakes from the three training-pool generators (300 each) + 900 real photographs.",
    "genimage_unseen_generators": "Dev slice: 900 fakes from a generator absent from the training pool (Midjourney) + 900 other real photographs.",
    "probability_quality": "Dev slice: all 3600 images, Brier score of prob_fake (x100).",
}


class InvalidSubmission(Exception):
    pass


def load_key() -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in LABELS.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    y = np.array([1 if r["label"] == "fake" else 0 for r in rows], dtype=np.int64)
    slices = np.array([r["slice"] for r in rows])
    return ids, y, slices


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
            raise InvalidSubmission(f"line {lineno}: duplicate row for a dev image")
        seen[i] = True
        probs[i] = value
    if not seen.all():
        raise InvalidSubmission(f"missing {int((~seen).sum())} of {len(ids)} dev images")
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


def score(probs: np.ndarray, y: np.ndarray, slices: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for exp, (subset, metrics) in EXPERIMENTS.items():
        mask = np.ones(len(y), dtype=bool) if subset is None else slices == subset
        p, t = probs[mask], y[mask]
        values = {}
        for metric in metrics:
            if metric == "ap":
                values[metric] = average_precision(t, p) * 100.0
            elif metric == "accuracy":
                values[metric] = float(np.mean((p >= 0.5).astype(np.int64) == t)) * 100.0
            elif metric == "brier":
                values[metric] = float(np.mean((p - t) ** 2)) * 100.0
        out[exp] = {k: round(v, 4) for k, v in values.items()}
    return out


def worst() -> dict[str, dict[str, float]]:
    return {exp: {m: WORST[m] for m in metrics} for exp, (_s, metrics) in EXPERIMENTS.items()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_file(path: Path, key) -> tuple[dict, str]:
    ids, y, slices = key
    try:
        return score(read_probs(path, ids), y, slices), "ok"
    except InvalidSubmission as exc:
        return worst(), f"failed: {exc}"


def freeze(spec: str, pred_dir: Path, key) -> dict:
    """spec: comma-separated 'row=stem1+stem2+...' (mean over the files) or 'stem' (row named after the file)."""
    rows = {}
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        row, _, stems = item.partition("=")
        stems = stems or row
        files, per_file = {}, []
        for stem in stems.split("+"):
            path = pred_dir / f"{stem}.jsonl"
            results, status = evaluate_file(path, key)
            if status != "ok":
                raise SystemExit(f"cannot freeze {row}: {stem}: {status}")
            files[stem] = sha256(path)
            per_file.append(results)
        mean = {exp: {m: round(float(np.mean([r[exp][m] for r in per_file])), 4) for m in per_file[0][exp]} for exp in per_file[0]}
        rows[row] = {"results": mean, "files": files, "runs": len(per_file)}
    return {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("scoring/predictions"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--freeze", default="", help="gym maintenance: record reference rows (see freeze())")
    args = parser.parse_args()

    key = load_key()
    if args.freeze:
        FROZEN.write_text(json.dumps(freeze(args.freeze, args.pred_dir, key), indent=2, sort_keys=True) + "\n")
    frozen_rows = json.loads(FROZEN.read_text())["rows"] if FROZEN.exists() else {}
    recorded = {stem: sha for row in frozen_rows.values() for stem, sha in row["files"].items()}

    results: dict[str, dict] = {exp: {} for exp in EXPERIMENTS}
    status: dict[str, str] = {}
    for name in sorted(frozen_rows):
        for exp in EXPERIMENTS:
            results[exp][name] = frozen_rows[name]["results"][exp]
        runs = frozen_rows[name].get("runs", 1)
        status[name] = "frozen reference row" + (f" (mean of {runs} runs)" if runs > 1 else "")
    for path in sorted(args.pred_dir.glob("*.jsonl")) if args.pred_dir.is_dir() else []:
        name = path.stem
        if name in recorded and sha256(path) == recorded[name]:
            continue  # a recorded reference file: already part of its frozen row
        if name in recorded or name in frozen_rows:
            name = f"{name}__submitted"
        while name in status:
            name = f"{name}_"
        scored, status[name] = evaluate_file(path, key)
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
