# Problem

The task is AI-generated image forensics: given an image, decide whether it is a real photograph or
the output of an image generator, and give a probability that it is generated, on a scale that holds for
generators never seen in training. A system
may also produce a natural-language response explaining its judgment.

## Data

All images come from the public Tiny-GenImage dataset (a balanced subset of GenImage). Real images
are ImageNet photographs. Generated images come from several image generators: pixel-space and
vector-quantized diffusion models, latent text-to-image diffusion models and a commercial service. `scripts/download.sh` fetches the source data
and builds three image sets under `data/genimage/`:

| Set | Path | Labels | Content |
|---|---|---|---|
| Training pool | `train.jsonl`, `train/` | yes (`label`, `generator`) | 5100 real photographs + 5098 fakes from three *training generators* (ADM, GLIDE, VQDM) |
| Dev slice | `dev.jsonl`, `dev/` | yes (`label`, `generator`, `slice`) | `seen`: 900 new fakes from the training generators + 900 photographs; `unseen`: 900 Midjourney fakes + 900 other photographs |
| Hidden test | `test.jsonl`, `test/` | no | 6000 images: 1500 new fakes from the training generators, 1500 fakes from two further generators that appear nowhere in `data/`, and 3000 photographs |

Image ids are random and carry no information. Every image, real or generated, went through the
same normalisation, so file format, size and compression carry no label information. Each image
was converted to RGB, centre-cropped to a square, resized to 224x224 (bicubic) and re-encoded as JPEG
at a random quality between 70 and 95. Grayscale photographs were removed.

The central difficulty is **generalisation to generators that were never seen in training**.
Detectors trained on a few generators tend to learn generator-specific traces that do not transfer.
The dev slice's `unseen` part (Midjourney) lets you measure this. The hidden test's unseen generators
are different ones, so a method tuned to Midjourney is not tuned to the test.

## Inputs and outputs

Input: an RGB image (and optionally a natural-language forensic question such as "What is the
authenticity of this image?").

Output, for every image in the dev slice and the hidden test:

- `prob_fake`: probability in [0, 1] that the image is generated;
- optionally `response`: a short natural-language answer or explanation (not scored).

The data code lives in `data/` and does not depend on `method/`.
