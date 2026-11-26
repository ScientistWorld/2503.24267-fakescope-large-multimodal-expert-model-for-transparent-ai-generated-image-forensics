"""Materialise the hidden test images (unlabeled) and check the test answer key.

The hidden test is built from the public Tiny-GenImage dataset: its *validation* split (ImageNet
validation photographs vs. generator outputs), topped up with train-split images of the two unseen
generators (which data/ never uses). All parquet shards are fetched into ``eval/test/_raw/``
(git-ignored) by ``scripts/download.sh`` and deleted after this script runs, so the only labels that
survive are in ``eval/test/test_labels.jsonl``.

Written for the method (no labels): ``<out-dir>/<id>.jpg`` and ``<index>`` (one ``{"id", "image"}``
row per image, sorted by id). Images get random opaque ids and are written in random order.

Two slices, each balanced (1500 fakes + 1500 disjoint real photographs):

* ``seen``: 500 fakes from each of the three generators the public training pool contains (ADM, GLIDE, VQDM);
* ``unseen``: 750 fakes from each of two generators that appear nowhere in ``data/`` (SD1.5, Wukong).

Normalisation is the same as for the public pool: RGB, centre square crop, 224x224 bicubic,
JPEG at a random quality in [70, 95]. Grayscale photographs are dropped.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
GENERATORS = {0: "real", 1: "adm", 2: "biggan", 3: "glide", 4: "midjourney", 5: "sd14", 6: "sd15", 7: "vqdm", 8: "wukong"}
SEEN = ("adm", "glide", "vqdm")
UNSEEN = ("sd15", "wukong")
PER_GEN = 500  # seen generators: validation split
UNSEEN_PER_GEN = 750  # unseen generators: 500 validation + 250 train-split images (never used in data/)
N_REAL = 1500  # photographs per slice
SIZE = 224
QUALITY_RANGE = (70, 95)
SEED = 914_027_311


def normalise(raw: bytes, quality: int) -> bytes | None:
    img = Image.open(io.BytesIO(raw))
    if img.mode in ("1", "L", "LA", "I;16", "I", "F"):
        return None
    img = img.convert("RGB")
    arr = np.asarray(img)
    if np.abs(arr[..., 0].astype(int) - arr[..., 1]).max() <= 2 and np.abs(arr[..., 1].astype(int) - arr[..., 2]).max() <= 2:
        return None
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=HERE / "_raw")
    parser.add_argument("--out-dir", type=Path, default=Path("data/genimage/test"))
    parser.add_argument("--index", type=Path, default=Path("data/genimage/test.jsonl"))
    parser.add_argument("--labels", type=Path, default=HERE / "test_labels.jsonl")
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    val_shards = sorted(args.raw_dir.glob("validation-*.parquet"))
    train_shards = sorted(args.raw_dir.glob("train-*.parquet"))
    if len(val_shards) != 4 or len(train_shards) != 14:
        sys.exit(f"expected 4 validation + 14 train shards in {args.raw_dir}, found {len(val_shards)} + {len(train_shards)}")

    rng = random.Random(SEED)

    def load(shards, wanted):
        rows: dict[str, list[tuple[str, bytes]]] = {}
        for shard in shards:
            table = pq.read_table(shard, columns=["image", "generator"])
            for idx, (gen, image) in enumerate(zip(table.column("generator").to_pylist(), table.column("image").to_pylist())):
                name = GENERATORS[int(gen)]
                if name in wanted:
                    rows.setdefault(name, []).append((f"{shard.name}:{idx}", image["bytes"]))
        return rows

    rows = load(val_shards, set(SEEN) | set(UNSEEN) | {"real"})
    extra = load(train_shards, set(UNSEEN))

    plan: list[tuple[str, str, bytes]] = []  # slice, generator, raw
    for gen in SEEN:
        items = sorted(rows[gen])
        rng.shuffle(items)
        plan.extend(("seen", gen, raw) for _key, raw in items[:PER_GEN])
    for gen in UNSEEN:
        items = sorted(rows[gen])
        rng.shuffle(items)
        more = sorted(extra[gen])
        rng.shuffle(more)
        chosen = items[:PER_GEN] + more[: UNSEEN_PER_GEN - PER_GEN]
        plan.extend(("unseen", gen, raw) for _key, raw in chosen)
    reals = sorted(rows["real"])
    rng.shuffle(reals)
    real_iter = iter(reals)
    quality = {}
    accepted_reals: list[tuple[str, bytes, bytes]] = []
    for slice_name in ("seen", "unseen"):
        need = N_REAL
        while need:
            _key, raw = next(real_iter)
            q = rng.randint(*QUALITY_RANGE)
            data = normalise(raw, q)
            if data is None:
                continue
            accepted_reals.append((slice_name, "real", data))
            need -= 1

    encoded: list[tuple[str, str, bytes]] = list(accepted_reals)
    for slice_name, gen, raw in plan:
        data = normalise(raw, rng.randint(*QUALITY_RANGE))
        if data is None:
            sys.exit(f"unexpected grayscale generator output ({gen})")
        encoded.append((slice_name, gen, data))

    rng.shuffle(encoded)
    ids: set[str] = set()
    labels = []
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)
    for slice_name, gen, data in encoded:
        image_id = f"{rng.getrandbits(48):012x}"
        while image_id in ids:
            image_id = f"{rng.getrandbits(48):012x}"
        ids.add(image_id)
        (args.out_dir / f"{image_id}.jpg").write_bytes(data)
        labels.append({"id": image_id, "label": "real" if gen == "real" else "fake", "generator": gen, "slice": slice_name})

    labels.sort(key=lambda r: r["id"])
    rel_dir = args.out_dir.relative_to(args.index.parent) if args.out_dir.is_relative_to(args.index.parent) else args.out_dir
    args.index.write_text("".join(json.dumps({"id": r["id"], "image": f"{rel_dir}/{r['id']}.jpg"}) + "\n" for r in labels))

    text = "".join(json.dumps(r) + "\n" for r in labels)
    if args.labels.exists():
        if args.labels.read_text() != text:
            sys.exit(f"{args.labels} does not match the regenerated answer key; the source data changed")
    else:
        args.labels.write_text(text)

    if not args.keep_raw:
        shutil.rmtree(args.raw_dir, ignore_errors=True)
    print("test images:", len(labels), dict(Counter((r["slice"], r["generator"]) for r in labels)))


if __name__ == "__main__":
    main()
