#!/usr/bin/env bash
# Estimated downloads: CIFAR-10 (~170 MB compressed) and CLIP ViT-L/14 (~1.7 GB). Disk use after extraction/download is ~2 GB.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10 ]; then
  tmpdir="$(mktemp -d)"
  curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o "$tmpdir/cifar-10-python.tar.gz"
  tar -xzf "$tmpdir/cifar-10-python.tar.gz" -C "$tmpdir"
  mv "$tmpdir/cifar-10-batches-py" data/downloads/cifar-10
  rm -rf "$tmpdir"
fi

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 --local-dir data/downloads/clip-vit-large-patch14
fi
