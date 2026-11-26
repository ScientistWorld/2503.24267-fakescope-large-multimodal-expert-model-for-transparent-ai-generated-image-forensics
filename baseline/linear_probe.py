"""Linear-probe detectors on frozen vision features (a separate classifier head, no language model).

``--encoder clip`` is the UnivFD baseline the paper compares against (CLIP ViT-L/14 image embedding
+ a linear classifier, retrained on the same training images). ``--encoder lmm_vision`` probes the
LMM's own frozen vision tower (CLIP ViT-L/14-336 of TinyLLaVA, mean-pooled penultimate-layer patch
features, i.e. what the LMM's projector receives): the auxiliary-classifier route that token
soft-scoring is meant to make unnecessary (paper Table IX(i)).

The classifier is an L2-regularised logistic regression on standardised features, fitted on the
training pool; its regularisation strength is chosen by AP on the public dev slice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_uint8(records: list[dict], data_dir: Path) -> np.ndarray:
    out = np.empty((len(records), 224, 224, 3), dtype=np.uint8)
    for i, rec in enumerate(records):
        with Image.open(data_dir / rec["image"]) as img:
            out[i] = np.asarray(img.convert("RGB"))
    return out


@torch.no_grad()
def features(encoder: str, pixels: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    import torch.nn.functional as F

    if encoder == "clip":
        from transformers import CLIPVisionModelWithProjection

        model = CLIPVisionModelWithProjection.from_pretrained("data/downloads/clip-vit-large-patch14").to(device).eval()
        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

        def run(x):
            x = (x - mean) / std
            return model(pixel_values=x).image_embeds
    else:
        from transformers import LlavaForConditionalGeneration

        lmm = LlavaForConditionalGeneration.from_pretrained("data/downloads/tiny-llava-v1-hf", dtype=torch.float32)
        model = lmm.model.vision_tower.to(device).eval()
        del lmm
        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

        def run(x):
            x = F.interpolate(x, size=(336, 336), mode="bicubic", align_corners=False).clamp(0, 1)
            hidden = model(pixel_values=(x - mean) / std, output_hidden_states=True).hidden_states[-2]
            return hidden[:, 1:].mean(dim=1)

    feats = []
    for b in range(0, len(pixels), batch):
        x = torch.from_numpy(pixels[b : b + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feats.append(run(x).float().cpu().numpy())
    return np.concatenate(feats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["clip", "lmm_vision"], default="clip")
    parser.add_argument("--data-dir", type=Path, default=Path("data/genimage"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path(f"scoring/predictions/{args.encoder}_linear_probe.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = read_jsonl(args.data_dir / "train.jsonl")
    dev = read_jsonl(args.data_dir / "dev.jsonl")
    test = read_jsonl(args.data_dir / "test.jsonl")
    allrec = train + dev + test
    feats = features(args.encoder, load_uint8(allrec, args.data_dir), device)
    x_train, x_dev, x_test = feats[: len(train)], feats[len(train) : len(train) + len(dev)], feats[len(train) + len(dev) :]
    y_train = np.array([r["label"] == "fake" for r in train], dtype=int)
    y_dev = np.array([r["label"] == "fake" for r in dev], dtype=int)

    scaler = StandardScaler().fit(x_train)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000).fit(scaler.transform(x_train), y_train)
        ap = average_precision_score(y_dev, clf.predict_proba(scaler.transform(x_dev))[:, 1])
        print(json.dumps({"encoder": args.encoder, "C": c, "dev_ap": round(ap * 100, 3)}), flush=True)
        if best is None or ap > best[0]:
            best = (ap, clf)
    clf = best[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for recs, x in ((dev, x_dev), (test, x_test)):
            for rec, p in zip(recs, clf.predict_proba(scaler.transform(x))[:, 1]):
                f.write(json.dumps({"id": rec["id"], "prob_fake": float(p)}) + "\n")


if __name__ == "__main__":
    main()
