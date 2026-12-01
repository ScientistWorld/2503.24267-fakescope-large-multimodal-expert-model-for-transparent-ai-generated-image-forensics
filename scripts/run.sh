#!/usr/bin/env bash
# Job entry point (one GPU, everything sequential, so nothing else runs beside the reference runs).
# Reproduces the reference end to end: checks the image sets, trains and scores the reference method
# (three seeds, plus its argmax ablation), runs the baselines and the remaining ablations, records the
# reference rows that eval/ keeps fixed (eval/{train,test}/reference_runs/), and scores everything on the dev
# slice and the hidden test. Stages resume from saved outputs (RESUME=1). On one H100 the whole run takes
# about 1.5 h (about 10 min per training run).
# The hardening variants and shortcut battery are in redteam/hardening/ (run_variants.sh, score.py,
# shortcuts.py); see HARDENING.md.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 RESUME=1
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
bash scripts/download.sh                 # offline: everything is already on disk, this only checks the image sets
PART=reference bash scripts/method.sh    # fakescope_lmm x3 seeds + argmax ablation
bash scripts/baseline.sh                 # random scores, CLIP linear probe
PART=ablations bash scripts/method.sh    # zero-shot LMM, absolute-only x3 seeds
bash scripts/freeze_reference.sh         # reference rows -> eval/{train,test}/reference_runs + frozen_reference.json
bash scripts/evaluate.sh                 # scoring/scores_train.json, scoring/scores_test.json
python validate.py --post-design
