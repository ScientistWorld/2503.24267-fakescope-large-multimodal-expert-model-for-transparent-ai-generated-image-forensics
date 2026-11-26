#!/usr/bin/env bash
# Fetches every pre-existing artifact from public Hugging Face repositories (pinned revisions)
# and builds the image sets under data/genimage/.
#   - Tiny-GenImage parquet shards (TheKernel01/Tiny-GenImage): train 6.6 GB, validation 1.75 GB
#   - LLaVA-Interleave-Qwen-0.5B (llava-hf/llava-interleave-qwen-0.5b-hf): 1.7 GB
#   - CLIP ViT-L/14 (openai/clip-vit-large-patch14): 1.7 GB (linear-probe baseline)
# Prepared images take ~0.4 GB. Needs python with numpy, pillow and pyarrow.
set -euo pipefail
cd "$(dirname "$0")/.."

HF=https://huggingface.co
DATA_REV=89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69
LLAVA_REV=1090956dd1c79bc93ae98dcf395590369435ec91
CLIP_REV=32bd64288804d66eefd0ccbe215aa642df71cc41

fetch() {  # url dest
  if [ -s "$2" ]; then return 0; fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 --retry-delay 5 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

mkdir -p data/downloads

LLAVA_DIR=data/downloads/llava-interleave-qwen-0.5b
for f in config.json generation_config.json preprocessor_config.json processor_config.json chat_template.json \
         special_tokens_map.json tokenizer.json tokenizer_config.json added_tokens.json vocab.json merges.txt model.safetensors; do
  fetch "$HF/llava-hf/llava-interleave-qwen-0.5b-hf/resolve/$LLAVA_REV/$f" "$LLAVA_DIR/$f"
done

CLIP_DIR=data/downloads/clip-vit-large-patch14
for f in config.json preprocessor_config.json model.safetensors; do
  fetch "$HF/openai/clip-vit-large-patch14/resolve/$CLIP_REV/$f" "$CLIP_DIR/$f"
done

# Image sets. All raw parquet shards (which carry labels for every generator, including the ones held
# out for the hidden test) go to the git-ignored eval/test/_raw/ and are deleted once the image sets
# exist: data/ keeps only the training pool, the labeled dev slice and the unlabeled test images.
if [ ! -s data/genimage/train.jsonl ] || [ ! -s data/genimage/dev.jsonl ] || [ ! -s data/genimage/test.jsonl ]; then
  RAW=eval/test/_raw
  for i in $(seq -f "%05g" 0 13); do
    fetch "$HF/datasets/TheKernel01/Tiny-GenImage/resolve/$DATA_REV/data/train-$i-of-00014.parquet" "$RAW/train-$i-of-00014.parquet"
  done
  for i in $(seq -f "%05g" 0 3); do
    fetch "$HF/datasets/TheKernel01/Tiny-GenImage/resolve/$DATA_REV/data/validation-$i-of-00004.parquet" "$RAW/validation-$i-of-00004.parquet"
  done
  rm -rf data/genimage
  python data/prepare_genimage.py --shards "$RAW" --out data/genimage
  python eval/test/prepare_test.py --raw-dir "$RAW" --out-dir data/genimage/test --index data/genimage/test.jsonl  # deletes $RAW
fi
