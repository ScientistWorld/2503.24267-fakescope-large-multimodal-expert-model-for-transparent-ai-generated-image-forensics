# Method

FakeScope builds a multimodal forensic expert model by instruction-tuning a LLaVA-style vision-language model on FakeInstruct, a large instruction dataset derived from FakeChain forensic reasoning.

Paper method components:

- FakeChain: balanced real/fake image tuples with structured visual trace reasoning.
- ACoTI: a human-machine collection pipeline with steering categories, expert demonstrations, and few-shot chain-of-thought prompting of strong teacher models.
- FakeInstruct: about 2M visual instructions covering absolute authenticity, holistic reasoning, fine-grained trace evidence, and extended forensic discussion.
- FakeScope: a LLaVA-style architecture. The paper freezes the vision encoder and full-parameter fine-tunes the modality projector and language model.
- Token soft-scoring: at inference, prompt the model with a standardized authenticity question and normalize logits for anchor tokens such as `fake` and `real` with a softmax to obtain quantitative fake/real probabilities.

The reference implementation is `method/fakescope_lmm.py` (run by `scripts/method.sh`):

- Backbone: TinyLLaVA-1.4B (`bczhou/tiny-llava-v1-hf`), the LLaVA-1.5 architecture at small scale: CLIP ViT-L/14-336
  (576 patch tokens) -> 2-layer MLP projector -> TinyLlama-1.1B. The paper uses 7B LLaVA-v1.5 and mPLUG-Owl2.
- Instruction tuning on the training pool only, in the LLaVA-1.5 conversation template: per image the standard
  authenticity question ("What is the authenticity of this image?" -> "This image is fake/real."), a yes/no and a
  one-word variant, and one contextual turn on the image's provenance (generator family, or camera photograph).
  The paper's FakeInstruct (2M teacher-written reasoning instructions) is not available; this templated set is the
  scaled stand-in. `--instructions absolute` drops the contextual turn (paper Table VIII, "only absolute").
- Vision encoder frozen; projector and the whole language model fully fine-tuned (AdamW, lr 2e-5, cosine schedule
  with 3% warmup, no weight decay, bf16 autocast), batch 16, 2 epochs, no augmentation.
- Token soft-scoring at inference: softmax over the next-token logits of `fake` and `real` after
  "USER: <image>\nWhat is the authenticity of this image? ASSISTANT: This image is".

The reference row is the mean of three training seeds. Its ablations are the hard argmax decision instead of
soft-scoring (Table IX iv), training without the contextual turn (Table VIII), and the untuned LMM with the same
soft-scoring (zero-shot). Baselines: random scores and a UnivFD-style linear probe on frozen CLIP ViT-L/14 features.
