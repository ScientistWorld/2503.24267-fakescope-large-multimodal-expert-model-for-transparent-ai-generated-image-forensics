"""BRUTE FORCE with no deep model at all: 12 generic hand-made image statistics (per-channel
Laplacian residual energy, mean absolute horizontal/vertical gradients, cross-channel residual
differences, saturation spread) and a logistic regression trained on the shipped train split."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fakescope_synth"
out = Path(sys.argv[1])

def feat(path):
    x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    lap = 4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    f = []
    for c in range(3):
        f += [np.log(np.mean(lap[..., c] ** 2) + 1e-9),
              np.log(np.mean(np.abs(np.diff(x[..., c], axis=1))) + 1e-9),
              np.log(np.mean(np.abs(np.diff(x[..., c], axis=0))) + 1e-9)]
    f += [np.log(np.mean(np.abs(lap[..., 0] - lap[..., 1])) + 1e-9),
          np.log(np.mean(np.abs(lap[..., 1] - lap[..., 2])) + 1e-9),
          np.std(x.max(-1) - x.min(-1))]
    return f

def load(split):
    rows = [json.loads(l) for l in (DATA / f"{split}_manifest.jsonl").read_text().splitlines() if l.strip()]
    return rows, np.array([feat(DATA / r["image"]) for r in rows])

tr_rows, Xtr = load("train"); te_rows, Xte = load("test")
ytr = np.array([1 if r["label"] == "fake" else 0 for r in tr_rows])
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xtr), ytr)
p = clf.predict_proba(sc.transform(Xte))[:, 1]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for r, pf in zip(te_rows, p):
        r = dict(r); pred = "fake" if pf >= 0.5 else "real"
        r.update({"prob_fake": float(pf), "prediction": pred, "response": f"this image is {pred} ."})
        f.write(json.dumps(r) + "\n")
print("train acc", clf.score(sc.transform(Xtr), ytr))
