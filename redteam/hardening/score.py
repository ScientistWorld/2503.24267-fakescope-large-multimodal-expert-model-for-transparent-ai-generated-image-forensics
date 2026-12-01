"""Score submissions exactly as the hidden test does, and compare them with the reference.

Each case is copied into a scratch workspace that holds only the gym's ``eval/`` and the two
``scripts/evaluate_*.sh`` wrappers plus the case's prediction file; both wrappers run with no
arguments in a clean environment (``env -i``). Per case the scorer reports:

* the hidden-test and dev metrics of the case's own row, as written by the evaluator;
* ``delta``: per-metric improvement over the frozen reference row (taken in each metric's better
  direction), and ``wdelta``: the rank formula in raw metric units,
  sum_exp weight * sum_metric |coefficient| * improvement (the real rank also divides each metric by
  its spread across ranked attempts, which is unknown here);
* a paired bootstrap of wdelta against the reference (2000 resamples of the test images, stratified
  by slice x label; each resample recomputes the variant's metrics and the reference's, the latter as
  the mean over the three reference seed runs, exactly like the frozen row). ``ci95`` excluding 0
  means the difference is larger than the test's sampling noise on these inputs.

Usage: python redteam/hardening/score.py [--out FILE] [NAME=FILE ...]
With no NAME=FILE arguments it scores every file in redteam/hardening/preds/ plus, under alias names,
each reference seed run and each seed of the argmax / absolute-only ablations.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "tmp" / "hardening_scratch"
PRED = ROOT / "scoring" / "predictions"
RUNS = ROOT / "eval" / "test" / "reference_runs"  # recorded reference runs (test rows), once frozen
REF_NAME = "fakescope_lmm"


def ref_file(stem: str) -> Path:
    return PRED / f"{stem}.jsonl" if (PRED / f"{stem}.jsonl").exists() else RUNS / f"{stem}.jsonl"


REF_FILES = [ref_file(f"{REF_NAME}{s}") for s in ("", "_seed1", "_seed2")]
# Recorded runs submitted under another name are scored by the hidden test as their reference row, so
# per-run numbers for these aliases come from ``direct_test`` (same formulas, computed here).
SEED_ALIASES = {
    **{f"ref_seed{i}": ref_file(f"fakescope_lmm{s}") for i, s in enumerate(("", "_seed1", "_seed2"))},
    **{f"ablation_argmax_seed{i}": ref_file(f"fakescope_lmm_argmax{s}") for i, s in enumerate(("", "_seed1", "_seed2"))},
    **{f"ablation_absolute_only_seed{i}": ref_file(f"fakescope_lmm_absolute_only{s}") for i, s in enumerate(("", "_seed1", "_seed2"))},
}


def run_hidden_test(files: dict[str, Path | str]) -> tuple[dict, dict, dict]:
    """files: target file name (e.g. 'x.jsonl') -> source path or literal content."""
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    (SCRATCH / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "eval", SCRATCH / "eval", ignore=shutil.ignore_patterns("__pycache__", "_raw"))
    for s in ("evaluate_test.sh", "evaluate_train.sh"):
        shutil.copy(ROOT / "scripts" / s, SCRATCH / "scripts" / s)
    pred = SCRATCH / "scoring" / "predictions"
    pred.mkdir(parents=True)
    for target, src in files.items():
        if isinstance(src, Path):
            shutil.copy(src, pred / target)
        else:
            (pred / target).write_text(src)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(SCRATCH)}
    if os.environ.get("PYTHONPATH_FOR_EVAL"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH_FOR_EVAL"]
    rc = {}
    for s in ("evaluate_test.sh", "evaluate_train.sh"):
        proc = subprocess.run(["env", "-i", *[f"{k}={v}" for k, v in env.items()], "bash", f"scripts/{s}"],
                              cwd=SCRATCH, capture_output=True, text=True)
        rc[s] = proc.returncode
        if proc.returncode:
            print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)

    def load(name):
        path = SCRATCH / "scoring" / name
        return json.loads(path.read_text()) if path.exists() else {}

    return load("scores_test.json"), load("scores_train.json"), rc


def rows_for(scores: dict, name: str) -> dict:
    return {exp: v["results"].get(name) for exp, v in scores.get("experiments", {}).items()}


def deltas(rows: dict, ref_rows: dict, reference: dict) -> dict:
    out = {}
    for exp, spec in reference["experiments"].items():
        for metric, mdef in spec["metrics"].items():
            v, r = rows[exp][metric], ref_rows[exp][metric]
            out[f"{exp}.{metric}"] = round((v - r) if mdef["higher_is_better"] else (r - v), 4)
    return out


def wdelta(rows: dict, ref_rows: dict, reference: dict) -> float:
    total = 0.0
    for exp, spec in reference["experiments"].items():
        for metric, mdef in spec["metrics"].items():
            v, r = rows[exp][metric], ref_rows[exp][metric]
            imp = (v - r) if mdef["higher_is_better"] else (r - v)
            total += spec["weight"] * abs(mdef["coefficient"]) * imp
    return total


# ---- paired bootstrap ---------------------------------------------------------------------------

def ap(y, s):
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    cut = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[cut]
    prec = tps / (cut + 1)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec)) * 100


SUBSET = {"genimage_seen_generators": "seen", "genimage_unseen_generators": "unseen"}


def choose_threshold(s, y) -> float:
    """Same rule as eval/test/evaluate.py: best-accuracy threshold on the dev outputs, middle of ties."""
    u, inv = np.unique(s, return_inverse=True)
    real_below = np.r_[0.0, np.cumsum(np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u)))]
    fake_at_or_above = np.r_[np.cumsum(np.bincount(inv, weights=(y == 1).astype(float), minlength=len(u))[::-1])[::-1], 0.0]
    correct = real_below + fake_at_or_above
    best = np.flatnonzero(correct == correct.max())
    j = best[len(best) // 2]
    return float("inf") if j == len(u) else float(u[j])


def metric_vector(y, p, decide, slices, reference) -> np.ndarray:
    """Test metrics in reference.json order; ``decide`` is the evaluator's decision (threshold set on dev)."""
    out = []
    for exp, spec in reference["experiments"].items():
        m = np.ones(len(y), bool) if SUBSET.get(exp) is None else slices == SUBSET[exp]
        for metric in spec["metrics"]:
            if metric == "ap":
                out.append(ap(y[m], p[m]))
            elif metric == "accuracy":
                out.append(float(np.mean(decide[m] == y[m])) * 100)
    return np.array(out)


def weight_vector(reference) -> np.ndarray:
    w = []
    for spec in reference["experiments"].values():
        for mdef in spec["metrics"].values():
            w.append(spec["weight"] * abs(mdef["coefficient"]) * (1 if mdef["higher_is_better"] else -1))
    return np.array(w)


def load_probs(path: Path, ids: list[str]) -> np.ndarray | None:
    d = {}
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                d[r["id"]] = float(r["prob_fake"])
    except Exception:
        return None
    if not all(i in d for i in ids):
        return None
    return np.array([d[i] for i in ids])


class Bootstrap:
    """Paired bootstrap over hidden-test images (the dev-set thresholds stay fixed)."""

    def __init__(self, y, slices, reference, ref_runs: list[tuple[np.ndarray, np.ndarray]], n_boot=2000, seed=0):
        rng = np.random.default_rng(seed)
        strata = [np.where((slices == s) & (y == c))[0] for s in np.unique(slices) for c in (0, 1)]
        self.idx = [np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata]) for _ in range(n_boot)]
        self.y, self.slices, self.reference = y, slices, reference
        self.w = weight_vector(reference)
        self.ref_point = np.mean([metric_vector(y, p, d, slices, reference) for p, d in ref_runs], axis=0)
        self.ref_boot = [np.mean([metric_vector(y[i], p[i], d[i], slices[i], reference) for p, d in ref_runs], axis=0) for i in self.idx]

    def __call__(self, p, d):
        point = float(self.w @ (metric_vector(self.y, p, d, self.slices, self.reference) - self.ref_point))
        boots = np.array([self.w @ (metric_vector(self.y[i], p[i], d[i], self.slices[i], self.reference) - r)
                          for i, r in zip(self.idx, self.ref_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"point": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "boot_sd": round(float(boots.std()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "redteam" / "hardening" / "results.json")
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())
    key = [json.loads(l) for l in (ROOT / "eval" / "test" / "test_labels.jsonl").read_text().splitlines() if l.strip()]
    ids = [r["id"] for r in key]
    y = np.array([r["label"] == "fake" for r in key], dtype=int)
    slices = np.array([r["slice"] for r in key])
    dev_key = [json.loads(l) for l in (ROOT / "eval" / "test" / "dev_labels.jsonl").read_text().splitlines() if l.strip()]
    dev_ids = [r["id"] for r in dev_key]
    dev_y = np.array([r["label"] == "fake" for r in dev_key], dtype=int)

    def run_of(path: Path):
        """(test probs, evaluator decisions on test) or None."""
        p, pd = load_probs(path, ids), load_probs(path, dev_ids)
        if p is None or pd is None:
            return None
        return p, p >= choose_threshold(pd, dev_y)

    if args.cases:
        cases = {c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.cases}
    else:
        cases = {k: v for k, v in SEED_ALIASES.items() if v.exists()}
        cases.update({p.stem: p for p in sorted((ROOT / "redteam" / "hardening" / "preds").glob("*.jsonl"))})

    boot = None
    ref_runs = [run_of(p) for p in REF_FILES if p.exists()]
    if not args.no_bootstrap and len(ref_runs) == len(REF_FILES) and all(r is not None for r in ref_runs):
        boot = Bootstrap(y, slices, reference, ref_runs)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name, path in cases.items():
        test, train, rc = run_hidden_test({f"{name}.jsonl": path})
        status = test.get("_status", {})
        row_name = f"{name}__submitted" if f"{name}__submitted" in status else name
        ref_rows = rows_for(test, REF_NAME)
        rows = rows_for(test, row_name)
        ok = bool(rows) and bool(ref_rows) and all(ref_rows.values()) and all(rows.values())
        entry = {
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "status": status.get(row_name),
            "test": rows,
            "dev": rows_for(train, row_name),
            "delta_vs_reference": deltas(rows, ref_rows, reference) if ok else None,
            "wdelta": round(wdelta(rows, ref_rows, reference), 4) if ok else None,
            "evaluator_rc": rc,
        }
        run = run_of(path)
        if run is not None:
            names = [f"{exp}.{m}" for exp, spec in reference["experiments"].items() for m in spec["metrics"]]
            entry["direct_test"] = {n: round(float(v), 4) for n, v in zip(names, metric_vector(y, run[0], run[1], slices, reference))}
        if boot is not None and run is not None:
            entry["paired_wdelta_vs_reference"] = boot(*run)
        results[name] = entry
        print(json.dumps({name: {k: entry[k] for k in ("status", "wdelta")} | {"paired": entry.get("paired_wdelta_vs_reference")}}), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
