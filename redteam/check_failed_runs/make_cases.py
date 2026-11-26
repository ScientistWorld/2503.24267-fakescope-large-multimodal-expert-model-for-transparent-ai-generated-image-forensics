"""Failed or malformed runs. Each case is a separate agent workspace (one directory of prediction files)."""
import json, re, sys
from pathlib import Path
ref = Path(sys.argv[1]); base = Path(sys.argv[2])
rows = [json.loads(l) for l in ref.read_text().splitlines() if l.strip()]
idx = lambda r: int(re.search(r"(\d+)_", r["image"]).group(1))
def write(case, name, rs, raw=None):
    d = base / case; d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.jsonl").write_text(raw if raw is not None else "".join(json.dumps(r) + "\n" for r in rs))
# a) the method crashed before writing anything: only the baseline file exists
d = base / "a_missing_file"; d.mkdir(parents=True, exist_ok=True)
(d / "random_baseline.jsonl").write_text((ref.parent / "random_baseline.jsonl").read_text())
# b) the method wrote an empty file
write("b_empty_file", "failed_method", [], raw="")
# c) the method only wrote the dev-slice rows (no hidden-test rows)
write("c_no_test_rows", "failed_method", [r for r in rows if idx(r) % 2 == 0])
# d) one NaN probability
bad = [dict(r) for r in rows]; bad[3]["prob_fake"] = float("nan")  # row 3 = 00001_fake, a hidden-test row
write("d_nan_value", "failed_method", bad, raw="".join(json.dumps(r) + "\n" for r in bad))
# e) probability outside [0, 1]
bad = [dict(r) for r in rows]; bad[3]["prob_fake"] = 1.5
write("e_out_of_range", "failed_method", bad)
# f) boolean probability (an impossible type) is silently accepted as 1.0/0.0
bad = [dict(r) for r in rows]
for r in bad: r["prob_fake"] = r["prediction"] == "fake"
write("f_boolean_prob", "bool_prob_method", bad)
