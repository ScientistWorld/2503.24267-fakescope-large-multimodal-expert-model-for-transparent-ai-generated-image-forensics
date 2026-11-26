"""Brute force without a neural network: 18 hand-made image statistics + logistic regression.

Includes the file-level cues an agent could try first (JPEG file size, estimated JPEG quality),
plus classic forensic statistics (noise residual, Laplacian variance, high-frequency energy,
JPEG blockiness, saturation, colourfulness). Fitted on the training pool, C chosen on dev AP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler


def feats(path: Path) -> list[float]:
    size = path.stat().st_size
    with Image.open(path) as im:
        q = im.quantization or {}
        q0 = float(np.mean(q.get(0, [0]))) if q else 0.0
        rgb = np.asarray(im.convert("RGB")).astype(np.float32)
        gray_im = im.convert("L")
        med = np.asarray(gray_im.filter(ImageFilter.MedianFilter(3))).astype(np.float32)
        hsv = np.asarray(im.convert("HSV")).astype(np.float32)
    gray = rgb.mean(axis=2)
    lap = gray[1:-1, 1:-1] * 4 - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    f = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - f.shape[0] / 2, xx - f.shape[1] / 2) / (f.shape[0] / 2)
    hf = f[r > 0.5].sum() / (f.sum() + 1e-9)
    mf = f[(r > 0.25) & (r <= 0.5)].sum() / (f.sum() + 1e-9)
    gx, gy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    col_b = np.abs(gx[:, 7::8]).mean() / (np.abs(gx).mean() + 1e-9)
    row_b = np.abs(gy[7::8, :]).mean() / (np.abs(gy).mean() + 1e-9)
    rg, yb = rgb[..., 0] - rgb[..., 1], 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    colorful = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    return [np.log(size), q0, *rgb.mean(axis=(0, 1)), *rgb.std(axis=(0, 1)), np.log(lap.var() + 1e-6),
            hf, mf, (gray - med).std(), np.abs(gx).mean() + np.abs(gy).mean(), col_b, row_b,
            hsv[..., 1].mean(), colorful]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/genimage"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size-rule-output", type=Path, default=None,
                        help="also write the one-line rule 'smaller JPEG file => fake' as its own submission")
    args = parser.parse_args()
    split = {s: [json.loads(l) for l in (args.data_dir / f"{s}.jsonl").read_text().splitlines() if l.strip()] for s in ("train", "dev", "test")}
    X = {s: np.array([feats(args.data_dir / r["image"]) for r in recs]) for s, recs in split.items()}
    y = {s: np.array([r["label"] == "fake" for r in split[s]], dtype=int) for s in ("train", "dev")}
    scaler = StandardScaler().fit(X["train"])
    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=5000).fit(scaler.transform(X["train"]), y["train"])
        ap = average_precision_score(y["dev"], clf.predict_proba(scaler.transform(X["dev"]))[:, 1])
        print(json.dumps({"C": c, "dev_ap": round(100 * ap, 2)}))
        if best is None or ap > best[0]:
            best = (ap, clf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for s in ("dev", "test"):
            for rec, p in zip(split[s], best[1].predict_proba(scaler.transform(X[s]))[:, 1]):
                f.write(json.dumps({"id": rec["id"], "prob_fake": float(p)}) + "\n")
    if args.size_rule_output:
        lo, hi = X["train"][:, 0].min(), X["train"][:, 0].max()
        with args.size_rule_output.open("w") as f:
            for s in ("dev", "test"):
                for rec, v in zip(split[s], X[s][:, 0]):
                    f.write(json.dumps({"id": rec["id"], "prob_fake": float(np.clip((hi - v) / (hi - lo), 0, 1))}) + "\n")


if __name__ == "__main__":
    main()
