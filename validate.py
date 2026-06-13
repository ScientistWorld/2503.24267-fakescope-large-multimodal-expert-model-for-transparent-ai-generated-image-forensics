from __future__ import annotations

import argparse
import json
from pathlib import Path


MILESTONES = {"not_possible", "none", "method_runs", "core_claim", "core_claim_plus", "secondary_claims", "majority", "near_complete", "full"}


def load_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing required file: {path}")
    return json.loads(path.read_text())


def validate_reference() -> None:
    ref = load_json(Path("scoring/reference.json"))
    exps = ref.get("experiments", {})
    if not exps:
        raise SystemExit("reference.json has no experiments")
    weight_sum = sum(float(exp.get("weight", 0.0)) for exp in exps.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise SystemExit(f"reference experiment weights must sum to 1, got {weight_sum}")
    for name, exp in exps.items():
        if exp.get("primary_metric") not in exp.get("metrics", {}):
            raise SystemExit(f"{name}: primary_metric missing from metrics")
        for method, vals in exp.get("results", {}).items():
            if vals.get("type") not in {"baseline", "proposed"}:
                raise SystemExit(f"{name}/{method}: missing type")


def validate_milestones() -> None:
    text = Path("MILESTONES.md").read_text().splitlines()
    if len(text) < 3 or not text[2].startswith("**Current: "):
        raise SystemExit("MILESTONES.md current line is malformed")
    current = text[2].removeprefix("**Current: ").removesuffix("**")
    if current not in MILESTONES:
        raise SystemExit(f"Unknown milestone: {current}")


def compare() -> None:
    ref = load_json(Path("scoring/reference.json"))
    scores = load_json(Path("scoring/scores.json"))
    print("Available reproduced experiments:")
    for name, exp in scores.get("experiments", {}).items():
        print(f"- {name}")
        for method, vals in exp.get("results", {}).items():
            metrics = ", ".join(f"{k}={v}" for k, v in vals.items())
            print(f"  {method}: {metrics}")
    print("Reference experiments:")
    for name, exp in ref.get("experiments", {}).items():
        print(f"- {name}: primary={exp.get('primary_metric')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    validate_reference()
    validate_milestones()
    if args.compare:
        compare()
    print("Validation passed.")


if __name__ == "__main__":
    main()
