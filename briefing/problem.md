# Problem

The task is AI-generated image forensics. Given an image, a system must determine whether it is real or AI-generated and produce outputs that can support transparent forensic analysis.

The minimum reusable gym task in this workspace is binary authenticity detection on a balanced image set. Real examples are natural CIFAR-10 images resized to a common resolution. Synthetic examples are generated from the same source images with deterministic artifact injection designed to mimic common synthesis traces: over-smoothed texture, checkerboard resampling, local contrast shifts, and edge halos.

Inputs:

- An RGB image.
- Optionally, a natural-language forensic question such as "What is the authenticity of this image?"

Expected outputs:

- A probability that the image is fake.
- A discrete label, `fake` or `real`.
- Optionally, a short natural-language response or explanation.

The dataset code lives in `data/` and is independent of the paper method. A future method must not import from `method/` to load data.
