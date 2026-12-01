# Overview

FakeScope targets transparent AI-generated image forensics: it should classify an image as real or fake and provide query-contingent forensic reasoning. The paper's central claim is that multimodal forensic instruction tuning plus token-based probability estimation gives strong detection and interpretable analysis without adding a separate classifier head.

This workspace packages a scaled reproduction on real generator outputs (Tiny-GenImage, a public subset of GenImage). It instruction-tunes a pretrained LLaVA-1.5-architecture model (TinyLLaVA-1.4B) with the paper's recipe (frozen vision encoder, fully fine-tuned projector and language model), scores the fake probability from the `fake`/`real` token logits, and evaluates average precision and thresholded accuracy on fakes from the training generators, on fakes from generators never seen in training, and on all images pooled.
