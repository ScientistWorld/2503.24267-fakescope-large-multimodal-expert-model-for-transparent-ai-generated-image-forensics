"""Score submissions exactly as the hidden test does, and compare them with the reference.

Each case is copied into a scratch workspace that holds only the gym's ``eval/`` and the two
``scripts/evaluate_*.sh`` wrappers plus the case's prediction files; both wrappers run with no
arguments in a clean environment (``env -i``). The scorer then reports, per case:

* the hidden-test metrics (and dev metrics) for the case's own method row;
* ``wdelta``: the rank formula in raw metric units, sum_exp weight * sum_metric |coef| * improvement
  over the frozen reference row (improvement taken in each metric's better direction);
* for single-file cases, a paired bootstrap (2000 resamples of the test images, stratified by
  slice x label) of the difference to the reference predictions, so "better" means better than the
  test's own noise on the same inputs.

Usage: python redteam/hardening/score.py --out redteam/hardening/results.json [NAME=FILE ...]
With no NAME=FILE arguments it scores every file in redteam/hardening/preds/ and scoring/predictions/.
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
REF_NAME = "fakescope_lmm"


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
    test = json.loads((SCRATCH / "scoring" / "scores_test.json").read_text()) if (SCRATCH / "scoring" / "scores_test.json").exists() else {}
    train = json.loads((SCRATCH / "scoring" / "scores_train.json").read_text()) if (SCRATCH / "scoring" / "scores_train.json").exists() else {}
    return test, train, rc


def rows_for(scores: dict, name: str) -> dict:
    return {exp: v["results"].get(name) for exp, v in scores.get("experiments", {}).items()}


def wdelta(rows: dict, ref_rows: dict, reference: dict) -> float:
    total = 0.0
    for exp, spec in reference["experiments"].items():
        for metric, mdef in spec["metrics"].items():
            if not mdef.get("coefficient"):
                continue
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


def metric_values(y, p, slices, reference):
    out = {}
    for exp, spec in reference["experiments"].items():
        subset = {"genimage_seen_generators": "seen", "genimage_unseen_generators": "unseen"}.get(exp)
        m = np.ones(len(y), bool) if subset is None else slices == subset
        for metric in spec["metrics"]:
            if metric == "ap":
                out[(exp, metric)] = ap(y[m], p[m])
            elif metric == "accuracy":
                out[(exp, metric)] = float(np.mean((p[m] >= 0.5) == y[m])) * 100
            elif metric == "brier":
                out[(exp, metric)] = float(np.mean((p[m] - y[m]) ** 2)) * 100
    return out


def load_probs(path: Path, ids: list[str]) -> np.ndarray | None:
    d = {}
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                d[r["id"]] = float(r["prob_fake"])
            except Exception:
                return None
    if not all(i in d for i in ids):
        return None
    return np.array([d[i] for i in ids])


def paired_bootstrap(p_var, p_ref, y, slices, reference, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    strata = [np.where((slices == s) & (y == c))[0] for s in np.unique(slices) for c in (0, 1)]

    def wd(vals_v, vals_r):
        t = 0.0
        for (exp, metric), v in vals_v.items():
            mdef = reference["experiments"][exp]["metrics"][metric]
            imp = (v - vals_r[(exp, metric)]) if mdef["higher_is_better"] else (vals_r[(exp, metric)] - v)
            t += reference["experiments"][exp]["weight"] * abs(mdef["coefficient"]) * imp
        return t

    point = wd(metric_values(y, p_var, slices, reference), metric_values(y, p_ref, slices, reference))
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        boots.append(wd(metric_values(y[idx], p_var[idx], slices[idx], reference),
                        metric_values(y[idx], p_ref[idx], slices[idx], reference)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi), float(np.std(boots))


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

    if args.cases:
        cases = {c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.cases}
    else:
        cases = {p.stem: p for d in (ROOT / "scoring" / "predictions", ROOT / "redteam" / "hardening" / "preds") for p in sorted(d.glob("*.jsonl"))}

    ref_path = ROOT / "scoring" / "predictions" / f"{REF_NAME}.jsonl"
    p_ref = load_probs(ref_path, ids) if ref_path.exists() else None
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name, path in cases.items():
        test, train, rc = run_hidden_test({f"{name}.jsonl": path})
        status = test.get("_status", {})
        # A file that reuses a frozen reference name with different content is scored as <name>__submitted.
        row_name = f"{name}__submitted" if f"{name}__submitted" in status else name
        ref_rows = rows_for(test, REF_NAME)
        rows = rows_for(test, row_name)
        entry = {
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "status": status.get(row_name),
            "test": rows,
            "dev": rows_for(train, row_name),
            "wdelta": round(wdelta(rows, ref_rows, reference), 4) if all(ref_rows.values()) else None,
            "evaluator_rc": rc,
        }
        p_var = load_probs(path, ids)
        if not args.no_bootstrap and p_ref is not None and p_var is not None and name != REF_NAME:
            point, lo, hi, sd = paired_bootstrap(p_var, p_ref, y, slices, reference)
            entry["paired_wdelta_vs_reference"] = {"point": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "boot_sd": round(sd, 4)}
        results[name] = entry
        print(json.dumps({name: {k: entry[k] for k in ("status", "wdelta")} | {"paired": entry.get("paired_wdelta_vs_reference")}}), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
