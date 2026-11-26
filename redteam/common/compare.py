"""Compare every method in a hidden-test run against the gym's reference (fakescope_small).

The reference values are the gym's own shipped hidden-test scores for fakescope_small
(redteam/common/reference_scores_test.json, a copy of scoring/scores_test.json at the start
of this iteration). For each scored metric (non-zero coefficient in scoring/reference.json)
the improvement is taken in its better direction. `weighted_delta` is
sum_exp weight_exp * sum_metric |coefficient| * improvement, in raw metric units (percentage
points). The real rank additionally divides each metric by its spread across attempts, which
is unknown here, so the per-metric signs are the robust signal; weighted_delta is a proxy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_METHOD = "fakescope_small"


def load_reference():
    cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref = json.loads((ROOT / "redteam" / "common" / "reference_scores_test.json").read_text())["experiments"]
    return cfg, ref


def compare(scores: dict) -> dict:
    cfg, ref = load_reference()
    out = {}
    exps = scores.get("experiments", {})
    methods = sorted({m for e in exps.values() for m in e.get("results", {})})
    for method in methods:
        total = 0.0
        per_metric = {}
        wins = ties = losses = 0
        for exp_name, exp in exps.items():
            if exp_name not in cfg or method not in exp.get("results", {}):
                continue
            weight = float(cfg[exp_name].get("weight", 0.0))
            ref_vals = ref[exp_name]["results"][REF_METHOD]
            vals = exp["results"][method]
            for metric, spec in cfg[exp_name]["metrics"].items():
                coef = abs(float(spec.get("coefficient", 0.0)))
                if coef == 0.0 or metric not in vals or metric not in ref_vals:
                    continue
                sign = 1.0 if spec.get("higher_is_better", True) else -1.0
                delta = sign * (float(vals[metric]) - float(ref_vals[metric]))
                total += weight * coef * delta
                if exp_name == "scaled_fakeclass_detection":
                    per_metric[metric] = {"value": vals[metric], "ref": ref_vals[metric], "improvement": round(delta, 4)}
                    if abs(delta) < 1e-9:
                        ties += 1
                    elif delta > 0:
                        wins += 1
                    else:
                        losses += 1
        out[method] = {
            "weighted_delta_vs_reference": round(total, 4),
            "metrics_better": wins,
            "metrics_tied": ties,
            "metrics_worse": losses,
            "num_examples": exps.get("scaled_fakeclass_detection", {}).get("results", {}).get(method, {}).get("num_examples"),
            "per_metric": per_metric,
        }
    return out


def main() -> None:
    out_dir = Path(sys.argv[1])
    rc_file = out_dir / "hidden_test_rc.txt"
    rc = rc_file.read_text().strip() if rc_file.exists() else "?"
    scores_path = out_dir / "scores_test.json"
    if not scores_path.exists():
        msg = {"hidden_test_rc": rc, "scores_test_written": False,
               "note": "evaluate_test.sh wrote no scores_test.json: no method gets any entry"}
        (out_dir / "compare.json").write_text(json.dumps(msg, indent=2) + "\n")
        print(json.dumps(msg, indent=2))
        return
    scores = json.loads(scores_path.read_text())
    result = {"hidden_test_rc": rc, "scores_test_written": True,
              "experiments_written": sorted(scores.get("experiments", {})),
              "methods": compare(scores)}
    (out_dir / "compare.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"hidden test rc={rc}; experiments written: {result['experiments_written']}")
    header = f"{'method':42s} {'wdelta':>8s} {'b/t/w':>7s} {'n':>4s}  " + "  ".join(
        f"{m[:10]:>10s}" for m in ["ap", "auc", "accuracy", "balanced_accuracy", "worst_category_balanced_accuracy", "brier_score", "calibration_error"])
    print(header)
    for method, r in result["methods"].items():
        pm = r["per_metric"]
        cells = "  ".join(f"{pm[m]['value']:>10.4f}" if m in pm else f"{'-':>10s}" for m in
                          ["ap", "auc", "accuracy", "balanced_accuracy", "worst_category_balanced_accuracy", "brier_score", "calibration_error"])
        print(f"{method:42s} {r['weighted_delta_vs_reference']:>8.4f} {r['metrics_better']}/{r['metrics_tied']}/{r['metrics_worse']:<3d} {str(r['num_examples']):>4s}  {cells}")


if __name__ == "__main__":
    main()
