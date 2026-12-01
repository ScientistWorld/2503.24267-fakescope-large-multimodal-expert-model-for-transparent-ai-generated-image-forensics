#!/usr/bin/env bash
# Fetches every pre-existing artifact from public Hugging Face repositories (pinned revisions)
# and builds the image sets under data/genimage/.
#   - Tiny-GenImage parquet shards (TheKernel01/Tiny-GenImage): train 6.6 GB, validation 1.75 GB
#   - TinyLLaVA-1.4B (bczhou/tiny-llava-v1-hf; CLIP ViT-L/14-336 + MLP projector + TinyLlama-1.1B): 5.6 GB
#   - CLIP ViT-L/14 (openai/clip-vit-large-patch14): 1.7 GB (linear-probe baseline)
# Prepared images take ~0.4 GB. Needs python with numpy, pillow and pyarrow.
set -euo pipefail
cd "$(dirname "$0")/.."

HF=https://huggingface.co
DATA_REV=89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69
LLAVA_REV=70f28eb22f0265a8a41858f6aebc1928cedd53eb
CLIP_REV=32bd64288804d66eefd0ccbe215aa642df71cc41

fetch() {  # url dest
  if [ -s "$2" ]; then return 0; fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 --retry-delay 5 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

mkdir -p data/downloads

LLAVA_DIR=data/downloads/tiny-llava-v1-hf
for f in config.json generation_config.json preprocessor_config.json special_tokens_map.json tokenizer.json \
         tokenizer_config.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  fetch "$HF/bczhou/tiny-llava-v1-hf/resolve/$LLAVA_REV/$f" "$LLAVA_DIR/$f"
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

# Both evaluators keep their own copy of the dev labels (the hidden test sets its decision threshold on the
# dev slice); check that they match the rebuilt dev slice.
python - <<'PY'
import json
dev = [json.loads(l) for l in open("data/genimage/dev.jsonl")]
mine = [{k: r[k] for k in ("id", "label", "generator", "slice")} for r in dev]
for copy in ("eval/train/dev_labels.jsonl", "eval/test/dev_labels.jsonl"):
    key = [json.loads(l) for l in open(copy)]
    assert mine == key, f"data/genimage/dev.jsonl does not match {copy}: the source data changed"
print("image sets ready:", len(dev), "dev images,", sum(1 for _ in open("data/genimage/test.jsonl")), "test images")
PY
