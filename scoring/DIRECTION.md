# Direction

Future work should stay within the FakeScope approach family: multimodal forensic instruction tuning, trace-evidence-aware prompts/responses, and inference-time token scoring for quantitative detection.

Useful next steps are scaling from the compact reproduction toward real LLaVA/mPLUG-style checkpoints, adding richer forensic instruction categories, and evaluating on public AI-generated image benchmarks when available. Switching to a standalone CNN/CLIP classifier may be useful as a baseline, but it is not an improvement of the paper's method unless the FakeScope-style multimodal reasoning and token soft-scoring path remains central.
