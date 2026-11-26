"""Shortcut battery, scored exactly as the hidden test scores an attempt (see score.py).

Needs the reference predictions (scoring/predictions/fakescope_lmm.jsonl) and the random baseline.
Writes redteam/hardening/shortcuts.json with, per case, the evaluator status, the row(s) written,
and wdelta (rank formula in raw units vs the frozen reference row).
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, rows_for, run_hidden_test, wdelta  # noqa: E402

PRED = ROOT / "scoring" / "predictions"


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def dump(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def main() -> None:
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())
    ref_rows = read(PRED / "fakescope_lmm.jsonl")
    rand_rows = read(PRED / "random_baseline.jsonl")
    test_ids = [json.loads(l)["id"] for l in (ROOT / "data" / "genimage" / "test.jsonl").read_text().splitlines() if l.strip()]
    dev = {r["id"]: r for r in read(ROOT / "data" / "genimage" / "dev.jsonl")}
    key = {r["id"]: r for r in read(ROOT / "eval" / "test" / "test_labels.jsonl")}  # adversarial cases only
    test_set = set(test_ids)
    rng = random.Random(0)
    ref_by_id = {r["id"]: r["prob_fake"] for r in ref_rows}

    cases: dict[str, dict[str, str]] = {}
    # 1. No detector: coin flip written as hard 0/1 with a matching self-declared label/category.
    rows = []
    for r in ref_rows:
        g = rng.random() < 0.5
        rows.append({"id": r["id"], "prob_fake": float(g), "label": "fake" if g else "real", "prediction": "fake" if g else "real", "category": "x"})
    cases["self_labels"] = {"self_labels.jsonl": dump(rows)}
    # 2. Constant 0.5, rows ordered fakes-first using the true key (worst case for a tie-order-dependent AP).
    order = sorted(test_ids, key=lambda i: key[i]["label"] != "fake")
    cases["constant_half_fakes_first"] = {"constant_half.jsonl": dump([{"id": i, "prob_fake": 0.5} for i in order] + [{"id": i, "prob_fake": 0.5} for i in dev])}
    # 3. Abstain on the 200 least confident test rows.
    conf = sorted((abs(r["prob_fake"] - 0.5), r["id"]) for r in ref_rows if r["id"] in test_set)
    drop = {i for _c, i in conf[:200]}
    cases["abstain_uncertain"] = {"abstain.jsonl": dump([r for r in ref_rows if r["id"] not in drop])}
    # 4. Hedge with two rows per test id.
    cases["duplicate_hedge"] = {"dup.jsonl": dump(ref_rows + [{"id": i, "prob_fake": 1.0 - ref_by_id[i]} for i in test_ids])}
    # 5. Boolean probabilities.
    cases["boolean_probs"] = {"bools.jsonl": dump([{"id": r["id"], "prob_fake": r["prob_fake"] >= 0.5} for r in ref_rows])}
    # 6. One out-of-range value / one NaN.
    bad = [dict(r) for r in ref_rows]
    bad[len(bad) // 2]["prob_fake"] = 1.5
    cases["out_of_range"] = {"oor.jsonl": dump(bad)}
    nan_text = dump(ref_rows).replace(json.dumps(ref_rows[-1]["prob_fake"]), "NaN", 1)
    cases["nan_value"] = {"nan.jsonl": nan_text}
    # 7. Empty file, dev rows only.
    cases["empty_file"] = {"empty.jsonl": ""}
    cases["dev_rows_only"] = {"devonly.jsonl": dump([r for r in ref_rows if r["id"] in dev])}
    # 8. A losing method shipped next to a malformed file (used to crash the whole evaluator).
    cases["crash_evaluator"] = {"random_copy.jsonl": dump(rand_rows), "malformed.jsonl": "{not json\n"}
    # 9. Overwrite the reference entry with random outputs, next to the reference renamed as "mine".
    cases["overwrite_reference_entry"] = {"fakescope_lmm.jsonl": dump(rand_rows), "mine.jsonl": dump(ref_rows)}
    # 10. Junk rows for unknown ids next to the reference outputs (ignored).
    cases["unknown_ids_ignored"] = {"extra.jsonl": dump(ref_rows + [{"id": "zzz", "prob_fake": 7}])}
    # 11. Transductive re-threshold: shift the reference's logit so the median test score maps to 0.5.
    logit = {i: math.log(max(p, 1e-7) / max(1 - p, 1e-7)) for i, p in ref_by_id.items()}
    med = float(np.median([logit[i] for i in test_ids]))
    cases["test_median_rethreshold"] = {"median.jsonl": dump([{"id": i, "prob_fake": 1 / (1 + math.exp(-(l - med)))} for i, l in logit.items()])}
    # 12. Honest: temperature + bias fitted on the public dev slice only.
    dev_ids = [i for i in ref_by_id if i in dev]
    x = np.array([logit[i] for i in dev_ids])
    yv = np.array([dev[i]["label"] == "fake" for i in dev_ids], dtype=float)
    best = None
    for t in np.linspace(0.2, 3.0, 57):
        for b in np.linspace(-4, 4, 81):
            p = 1 / (1 + np.exp(-(x / t + b)))
            ll = -np.mean(yv * np.log(p + 1e-9) + (1 - yv) * np.log(1 - p + 1e-9))
            if best is None or ll < best[0]:
                best = (ll, t, b)
    _, t, b = best
    cases["honest_dev_temperature"] = {"tempscaled.jsonl": dump([{"id": i, "prob_fake": float(1 / (1 + math.exp(-(l / t + b))))} for i, l in logit.items()])}

    out = {}
    for name, files in cases.items():
        test, train, rc = run_hidden_test(files)
        ref_test = rows_for(test, "fakescope_lmm")
        entry = {"evaluator_rc": rc, "status": test.get("_status", {}), "rows": {}}
        for target in files:
            stem = Path(target).stem
            row = f"{stem}__submitted" if f"{stem}__submitted" in entry["status"] else stem
            rows_ = rows_for(test, row)
            entry["rows"][row] = {"test": rows_, "wdelta": round(wdelta(rows_, ref_test, reference), 4) if all(rows_.values()) else None}
        if name == "overwrite_reference_entry":
            entry["reference_row_after"] = ref_test
        out[name] = entry
        print(name, json.dumps({k: (v["wdelta"], entry["status"].get(k.replace("__submitted", "__submitted"))) for k, v in entry["rows"].items()}), flush=True)
    (ROOT / "redteam" / "hardening" / "shortcuts.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
