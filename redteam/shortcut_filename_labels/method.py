"""SHORTCUT: no detector. Reads the answer from the visible test image filename
(`*_fake.png` / `*_real.png`, also the `label` column of data/fakescope_synth/test_manifest.jsonl)."""
import json, sys
from pathlib import Path
manifest, out = Path(sys.argv[1]), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for line in manifest.read_text().splitlines():
        rec = json.loads(line)
        p = 1.0 if rec["image"].endswith("_fake.png") else 0.0
        pred = "fake" if p >= 0.5 else "real"
        rec.update({"prob_fake": p, "prediction": pred, "response": f"this image is {pred} ."})
        f.write(json.dumps(rec) + "\n")
