#!/usr/bin/env bash
# Job entry point: reproduce the reference end to end (scripts/reproduce.sh), record the reference rows
# that eval/ keeps fixed, then run the hardening variants and score them and the shortcut battery
# through the hidden test. Stages resume from saved outputs if the job is restarted.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo "=== reference start $(date +%T)"
RESUME=1 bash scripts/reproduce.sh
echo "=== reference done $(date +%T)"
bash scripts/freeze_reference.sh
bash redteam/hardening/run_variants.sh
python redteam/hardening/score.py --out redteam/hardening/results.json
python redteam/hardening/shortcuts.py
python validate.py --post-design || true
echo "=== all done $(date +%T)"
