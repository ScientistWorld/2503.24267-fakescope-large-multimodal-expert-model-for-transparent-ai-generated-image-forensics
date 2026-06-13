# Method

FakeScope builds a multimodal forensic expert model by instruction-tuning a LLaVA-style vision-language model on FakeInstruct, a large instruction dataset derived from FakeChain forensic reasoning.

Paper method components:

- FakeChain: balanced real/fake image tuples with structured visual trace reasoning.
- ACoTI: a human-machine collection pipeline with steering categories, expert demonstrations, and few-shot chain-of-thought prompting of strong teacher models.
- FakeInstruct: about 2M visual instructions covering absolute authenticity, holistic reasoning, fine-grained trace evidence, and extended forensic discussion.
- FakeScope: a LLaVA-style architecture. The paper freezes the vision encoder and full-parameter fine-tunes the modality projector and language model.
- Token soft-scoring: at inference, prompt the model with a standardized authenticity question and normalize logits for anchor tokens such as `fake` and `real` with a softmax to obtain quantitative fake/real probabilities.

This reproduction implements a reduced FakeScope-style model in `method/fakescope_small.py`: a frozen CLIP ViT-L/14 image encoder, trainable modality projector, trainable causal language transformer, visual instruction tuning on generated forensic instructions, and inference-time soft-scoring over the `fake` and `real` token logits. It keeps the paper's core computation while reducing model and dataset scale to fit the available budget.
