# Progress

## What Works

- Paper artifacts were fetched from arXiv because the expected local `paper/2503.24267.md` was absent.
- The core method and paper metrics were extracted.
- A reduced FakeScope-style implementation is present in `method/`: frozen CLIP vision encoder, trainable projector/language transformer, visual instruction tuning, and token soft-scoring over `fake`/`real`.
- Dataset generation, baseline prediction, and evaluator scripts are implemented.

## Results

- No job results yet. The first submitted smoke run will write `scoring/scores.json`.
- Paper references are recorded in `scoring/reference.json`.

## Remaining

- Run the smoke reproduction in the container.
- If the method beats the random baseline on AP and accuracy, update milestones to `core_claim`; otherwise inspect training/evaluation errors and iterate.
- Scale train/test size and epochs after the smoke run if budget allows.

## Issues

- The provided local paper markdown/PDF path was missing; arXiv HTML/PDF/source were fetched manually.
- The official GitHub repository is effectively empty/pending release, and FakeChain/FakeInstruct are not available in the workspace.
- Full paper training uses 8 H20 GPUs and 7B LMMs for one epoch, which exceeds the reproduction budget.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- Paper data: FakeChain/FakeInstruct with 47,594 images and 2M instructions. Substitute: CIFAR-derived balanced real/fake forensic images plus generated visual instructions. Reason: the paper data are not released in the workspace and the official repo is pending.
- Paper model: 7B LLaVA-v1.5/mPLUG-Owl2 with full-parameter language-model tuning. Substitute: compact LLaVA-style transformer with frozen CLIP ViT-L/14, trainable projector, and trainable language transformer. Reason: the full 7B training setup requires substantially more GPU memory/time than the available budget, but the core computation is preserved.
- Paper evaluation: FakeBench, AntiFakePrompt, AIGCDetectBenchmark, WildRF, SynthWildX. Substitute: `scaled_fakeclass_detection`. Reason: public/gym-compatible minimum task needed before larger benchmark downloads and runs.
