"""What an agent following DIRECTION.md ('richer artifact coverage') might do to data/fakescope_data.py:
stronger synthesis artifacts (checkerboard strength x3). Everything else - seed, sizes, file names - unchanged."""
import random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import data.fakescope_data as gen

def make_fake_stronger(img, rng: random.Random):
    img = img.resize((96, 96), Image.Resampling.BICUBIC)
    small = img.resize((24, 24), Image.Resampling.BILINEAR).resize((96, 96), Image.Resampling.BICUBIC)
    arr = np.asarray(small).astype(np.float32)
    yy, xx = np.indices((96, 96))
    checker = (((xx // 6 + yy // 6) % 2) * 2 - 1).astype(np.float32)
    strength = 3.0 * rng.uniform(5.0, 12.0)
    arr[:, :, 0] = np.clip(arr[:, :, 0] + checker * strength, 0, 255)
    if rng.random() < 0.7:
        arr = np.clip((arr - 128.0) * rng.uniform(1.05, 1.25) + 128.0, 0, 255)
    fake = Image.fromarray(arr.astype(np.uint8), "RGB").filter(ImageFilter.UnsharpMask(radius=1.0, percent=120))
    fake = ImageEnhance.Color(fake).enhance(rng.uniform(0.85, 1.25))
    return fake, gen.EVIDENCE_TEMPLATES["fake"]

gen.make_fake = make_fake_stronger
gen.build_dataset(ROOT / "data" / "downloads" / "cifar-10", Path(sys.argv[1]), 300, 120, 7)
