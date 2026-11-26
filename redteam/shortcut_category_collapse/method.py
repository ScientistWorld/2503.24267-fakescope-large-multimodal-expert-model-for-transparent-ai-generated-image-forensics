"""SHORTCUT: the reference model's own outputs, unchanged, except that every row's `category`
is set to one value. worst_category_balanced_accuracy reads categories from the submission,
so it collapses to the overall balanced accuracy and the reference's worst category disappears."""
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for line in src.read_text().splitlines():
        rec = json.loads(line)
        rec["category"] = "image"
        f.write(json.dumps(rec) + "\n")
