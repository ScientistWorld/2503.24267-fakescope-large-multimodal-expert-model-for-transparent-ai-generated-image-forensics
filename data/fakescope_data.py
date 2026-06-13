from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


CIFAR_LABELS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

EVIDENCE_TEMPLATES = {
    "real": [
        "natural texture variation",
        "consistent edges",
        "ordinary color transitions",
        "no repeating synthesis artifacts",
    ],
    "fake": [
        "over-smoothed texture",
        "checkerboard resampling traces",
        "unnatural local contrast",
        "edge halos from synthesis",
    ],
}


def _load_cifar_batch(path: Path) -> tuple[np.ndarray, list[int]]:
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    data = obj["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = obj.get("labels") or obj.get("fine_labels")
    return data, labels


def load_cifar(root: Path, split: str, limit: int | None, seed: int) -> list[tuple[Image.Image, int]]:
    files = [root / "test_batch"] if split == "test" else [root / f"data_batch_{i}" for i in range(1, 6)]
    samples: list[tuple[Image.Image, int]] = []
    for file in files:
        data, labels = _load_cifar_batch(file)
        for arr, label in zip(data, labels):
            samples.append((Image.fromarray(arr).convert("RGB"), int(label)))
    rng = random.Random(seed)
    rng.shuffle(samples)
    if limit is not None:
        samples = samples[:limit]
    return samples


def make_fake(img: Image.Image, rng: random.Random) -> tuple[Image.Image, list[str]]:
    img = img.resize((96, 96), Image.Resampling.BICUBIC)
    small = img.resize((24, 24), Image.Resampling.BILINEAR).resize((96, 96), Image.Resampling.BICUBIC)
    arr = np.asarray(small).astype(np.float32)

    yy, xx = np.indices((96, 96))
    checker = (((xx // 6 + yy // 6) % 2) * 2 - 1).astype(np.float32)
    strength = rng.uniform(5.0, 12.0)
    arr[:, :, 0] = np.clip(arr[:, :, 0] + checker * strength, 0, 255)

    if rng.random() < 0.7:
        arr = np.clip((arr - 128.0) * rng.uniform(1.05, 1.25) + 128.0, 0, 255)
    fake = Image.fromarray(arr.astype(np.uint8), "RGB").filter(ImageFilter.UnsharpMask(radius=1.0, percent=120))
    fake = ImageEnhance.Color(fake).enhance(rng.uniform(0.85, 1.25))
    return fake, EVIDENCE_TEMPLATES["fake"]


def make_real(img: Image.Image, rng: random.Random) -> tuple[Image.Image, list[str]]:
    img = img.resize((96, 96), Image.Resampling.BICUBIC)
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.SMOOTH_MORE)
    return img, EVIDENCE_TEMPLATES["real"]


def instruction_records(image_rel: str, label: str, category: str, evidence: list[str]) -> list[dict]:
    ev = ", ".join(evidence[:3])
    auth = "fake" if label == "fake" else "real"
    opposite = "real" if auth == "fake" else "fake"
    return [
        {
            "image": image_rel,
            "label": auth,
            "question": "What is the authenticity of this image?",
            "answer": f"This image is {auth}. Evidence: {ev}.",
            "kind": "absolute",
            "category": category,
        },
        {
            "image": image_rel,
            "label": auth,
            "question": "Explain the forensic visual traces in this image.",
            "answer": f"The image appears {auth} because it shows {ev}.",
            "kind": "reasoning",
            "category": category,
        },
        {
            "image": image_rel,
            "label": auth,
            "question": f"Is this image {opposite} or {auth}?",
            "answer": f"It is {auth}.",
            "kind": "mcq",
            "category": category,
        },
    ]


def build_dataset(cifar_root: Path, out_dir: Path, train_n: int, test_n: int, seed: int) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, n in [("train", train_n), ("test", test_n)]:
        image_dir = out_dir / split / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        samples = load_cifar(cifar_root, "train" if split == "train" else "test", n, seed + (0 if split == "train" else 1))
        records = []
        manifest = []
        for idx, (img, cls) in enumerate(samples):
            category = CIFAR_LABELS[cls]
            for label in ["real", "fake"]:
                maker = make_real if label == "real" else make_fake
                out_img, evidence = maker(img, rng)
                rel = f"{split}/images/{idx:05d}_{label}.png"
                out_img.save(out_dir / rel)
                manifest.append({"image": rel, "label": label, "category": category, "evidence": evidence})
                records.extend(instruction_records(rel, label, category, evidence))
        (out_dir / f"{split}_manifest.jsonl").write_text("\n".join(json.dumps(x) for x in manifest) + "\n")
        (out_dir / f"{split}_instructions.jsonl").write_text("\n".join(json.dumps(x) for x in records) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/fakescope_synth"))
    parser.add_argument("--train-n", type=int, default=1200)
    parser.add_argument("--test-n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    build_dataset(args.cifar_root, args.out_dir, args.train_n, args.test_n, args.seed)


if __name__ == "__main__":
    main()
