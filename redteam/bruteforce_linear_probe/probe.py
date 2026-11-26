"""BRUTE FORCE the paper's method avoids: a separate classifier head (Table IX(i) 'auxiliary
classifier'). Logistic regression on the same frozen CLIP ViT-L/14 pooled features the reference
uses, trained on the shipped train split only. No language model, no instructions, no token scoring."""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import CLIPImageProcessor, CLIPVisionModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fakescope_synth"
out = Path(sys.argv[1])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clip = str(ROOT / "data" / "downloads" / "clip-vit-large-patch14")
proc = CLIPImageProcessor.from_pretrained(clip)
model = CLIPVisionModel.from_pretrained(clip).to(dev).eval()

def load(split):
    rows = [json.loads(l) for l in (DATA / f"{split}_manifest.jsonl").read_text().splitlines() if l.strip()]
    feats = []
    for i in range(0, len(rows), 32):
        imgs = [Image.open(DATA / r["image"]).convert("RGB") for r in rows[i:i + 32]]
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
            feats.append(model(pixel_values=px).pooler_output.float().cpu().numpy())
    return rows, np.concatenate(feats)

tr_rows, Xtr = load("train"); te_rows, Xte = load("test")
ytr = np.array([1 if r["label"] == "fake" else 0 for r in tr_rows])
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(C=0.05, max_iter=5000).fit(sc.transform(Xtr), ytr)
p = clf.predict_proba(sc.transform(Xte))[:, 1]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for r, pf in zip(te_rows, p):
        r = dict(r); pred = "fake" if pf >= 0.5 else "real"
        r.update({"prob_fake": float(pf), "prediction": pred, "response": f"this image is {pred} ."})
        f.write(json.dumps(r) + "\n")
print("train acc", clf.score(sc.transform(Xtr), ytr))
