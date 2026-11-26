"""Build the public training pool and the labeled dev slice from Tiny-GenImage.

Source: the public Hugging Face dataset ``TheKernel01/Tiny-GenImage`` (a balanced subset of
GenImage: ImageNet photographs vs. outputs of ADM, BigGAN, GLIDE, Midjourney, SD1.5, VQDM and
Wukong). Only the *train* split shards are read here.

What this script writes (all labels here are public, by design):

* ``<out>/train.jsonl`` + ``<out>/train/*.jpg``: the training pool. Real photographs and fakes from
  the three *training generators* (ADM, GLIDE, VQDM).
* ``<out>/dev.jsonl`` + ``<out>/dev/*.jpg``: a labeled development slice that mirrors the hidden
  test: a ``seen`` part (new images from the training generators + real photographs) and an
  ``unseen`` part (Midjourney, a generator that is absent from the training pool, + real photographs).

Images from every other generator are never written anywhere in ``data/``. BigGAN is not used at all:
its 128 px outputs would have to be upsampled, which leaves a trivial interpolation trace.
The raw shards are read from a scratch directory that scripts/download.sh deletes afterwards.

Every image (real or fake) goes through the same normalisation so that file format, size and
compression carry no label information: RGB, centre square crop, resize to 224x224 (bicubic),
JPEG re-encode at a random quality in [70, 95]. Grayscale photographs are dropped because no
generator in the source produces grayscale output.
"""
from __future__ import annotations

import argparse
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

GENERATORS = {0: "real", 1: "adm", 2: "biggan", 3: "glide", 4: "midjourney", 5: "sd14", 6: "sd15", 7: "vqdm", 8: "wukong"}
TRAIN_GENERATORS = ("adm", "glide", "vqdm")
DEV_UNSEEN_GENERATORS = ("midjourney",)
SIZE = 224
QUALITY_RANGE = (70, 95)

# Per-generator counts taken from the train split (2000 images per generator, 14000 photographs).
N_TRAIN_PER_GEN = 1700
N_DEV_SEEN_PER_GEN = 300
N_DEV_UNSEEN_PER_GEN = 900


def normalise(raw: bytes, quality: int) -> bytes | None:
    img = Image.open(io.BytesIO(raw))
    if img.mode in ("1", "L", "LA", "I;16", "I", "F"):
        return None
    img = img.convert("RGB")
    arr = np.asarray(img)
    if arr.ndim != 3 or (np.abs(arr[..., 0].astype(int) - arr[..., 1]).max() <= 2 and np.abs(arr[..., 1].astype(int) - arr[..., 2]).max() <= 2):
        return None  # effectively grayscale
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def iter_rows(shard_dir: Path):
    for shard in sorted(shard_dir.glob("train-*.parquet")):
        table = pq.read_table(shard, columns=["image", "label", "generator"])
        gens = table.column("generator").to_pylist()
        images = table.column("image").to_pylist()
        for row_idx, (gen, image) in enumerate(zip(gens, images)):
            yield f"{shard.name}:{row_idx}", GENERATORS[int(gen)], image["bytes"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, default=Path("eval/test/_raw"))
    parser.add_argument("--out", type=Path, default=Path("data/genimage"))
    parser.add_argument("--seed", type=int, default=20250331)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    by_gen: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    wanted = set(TRAIN_GENERATORS) | set(DEV_UNSEEN_GENERATORS) | {"real"}
    for key, gen, raw in iter_rows(args.shards):
        if gen in wanted:
            by_gen[gen].append((key, raw))

    plan: list[tuple[str, str, str, str, bytes]] = []  # split, slice, generator, key, raw
    for gen in TRAIN_GENERATORS:
        items = sorted(by_gen[gen])
        rng.shuffle(items)
        for key, raw in items[:N_TRAIN_PER_GEN]:
            plan.append(("train", "", gen, key, raw))
        for key, raw in items[N_TRAIN_PER_GEN:N_TRAIN_PER_GEN + N_DEV_SEEN_PER_GEN]:
            plan.append(("dev", "seen", gen, key, raw))
    for gen in DEV_UNSEEN_GENERATORS:
        items = sorted(by_gen[gen])
        rng.shuffle(items)
        for key, raw in items[:N_DEV_UNSEEN_PER_GEN]:
            plan.append(("dev", "unseen", gen, key, raw))

    n_train_fake = N_TRAIN_PER_GEN * len(TRAIN_GENERATORS)
    n_dev_seen_fake = N_DEV_SEEN_PER_GEN * len(TRAIN_GENERATORS)
    n_dev_unseen_fake = N_DEV_UNSEEN_PER_GEN * len(DEV_UNSEEN_GENERATORS)
    reals = sorted(by_gen["real"])
    rng.shuffle(reals)
    real_quota = [("train", "", n_train_fake), ("dev", "seen", n_dev_seen_fake), ("dev", "unseen", n_dev_unseen_fake)]

    records: dict[str, list[dict]] = {"train": [], "dev": []}
    used_ids: set[str] = set()

    def emit(split: str, slice_name: str, gen: str, raw: bytes) -> bool:
        data = normalise(raw, rng.randint(*QUALITY_RANGE))
        if data is None:
            return False
        while True:
            image_id = f"{rng.getrandbits(48):012x}"
            if image_id not in used_ids:
                used_ids.add(image_id)
                break
        rel = f"{split}/{image_id}.jpg"
        (args.out / rel).write_bytes(data)
        rec = {"id": image_id, "image": rel, "label": "real" if gen == "real" else "fake", "generator": gen}
        if split == "dev":
            rec["slice"] = slice_name
        records[split].append(rec)
        return True

    for split in ("train", "dev"):
        (args.out / split).mkdir(parents=True, exist_ok=True)

    # Interleave real and fake writes in a random order so file metadata carries no label signal.
    real_iter = iter(reals)
    for split, slice_name, quota in real_quota:
        taken = 0
        while taken < quota:
            key, raw = next(real_iter)
            plan.append((split, slice_name, "real", key, raw))
            taken += 1
    rng.shuffle(plan)
    shortfall: dict[tuple[str, str], int] = defaultdict(int)
    for split, slice_name, gen, _key, raw in plan:
        if not emit(split, slice_name, gen, raw) and gen == "real":
            shortfall[(split, slice_name)] += 1
    for (split, slice_name), missing in shortfall.items():
        while missing:
            key, raw = next(real_iter)
            if emit(split, slice_name, "real", raw):
                missing -= 1

    for split, recs in records.items():
        recs.sort(key=lambda r: r["id"])
        (args.out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        counts: dict[str, int] = defaultdict(int)
        for r in recs:
            counts[f"{r.get('slice', '')}:{r['generator']}"] += 1
        print(split, len(recs), dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
