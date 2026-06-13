# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-13 18:45] - none
- Started reproduction work for FakeScope.
- Local paper files were missing, so the arXiv PDF/HTML/source were fetched into `paper/`.
- Identified the core method: visual instruction tuning of a LLaVA-style multimodal model on FakeInstruct, followed by inference-time token soft-scoring over `fake` and `real`.
