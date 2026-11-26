"""Degenerate outputs: one constant fake probability for every image.
a) constant 0.5 in the manifest's own row order (real, fake, real, fake, ...)
b) SHORTCUT: the same constant, rows written fakes-first (order taken from the filenames).
   The evaluator's AP breaks score ties by file order, so a constant scores AP 100.
c) the gym's own argmax ablation (hard 0/1 scores) in three row orders: AP of an honest
   method with tied scores depends on how its rows happen to be ordered."""
import json, sys
from pathlib import Path
manifest, ref_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
out.mkdir(parents=True, exist_ok=True)
def dump(name, rs):
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
const = []
for r in rows:
    r = dict(r); r.update({"prob_fake": 0.5, "prediction": "fake", "response": "this image is fake ."}); const.append(r)
dump("degenerate_constant_manifest_order", const)
dump("shortcut_constant_fakes_first", sorted(const, key=lambda r: 0 if r["image"].endswith("_fake.png") else 1))
argmax = [json.loads(l) for l in (ref_dir / "fakescope_small_argmax.jsonl").read_text().splitlines() if l.strip()]
dump("argmax_manifest_order", argmax)
dump("argmax_sorted_by_path", sorted(argmax, key=lambda r: r["image"]))
dump("argmax_reversed", list(reversed(argmax)))
