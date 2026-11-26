#!/usr/bin/env bash
set -euo pipefail

uv pip install --system \
  torch torchvision \
  transformers \
  safetensors \
  pillow \
  numpy \
  scikit-learn \
  tqdm \
  huggingface_hub \
  pyarrow
