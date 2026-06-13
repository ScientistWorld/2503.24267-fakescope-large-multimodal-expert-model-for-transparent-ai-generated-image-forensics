# Overview

FakeScope targets transparent AI-generated image forensics: it should classify an image as real or fake and provide query-contingent forensic reasoning. The paper's central claim is that multimodal forensic instruction tuning plus token-based probability estimation gives strong detection and interpretable analysis without adding a separate classifier head.

This workspace packages a scaled reproduction. It generates a balanced forensic image dataset, trains a compact FakeScope-style vision-language model with the paper's frozen-vision/projector/language-model instruction-tuning structure, scores fake probability from `fake`/`real` token logits, and evaluates AP/AUC/accuracy from saved predictions.
