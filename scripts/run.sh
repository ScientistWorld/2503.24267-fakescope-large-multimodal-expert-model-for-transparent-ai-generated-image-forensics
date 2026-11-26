#!/usr/bin/env bash
# Red-team job: retrain variants / seeds / brute-force detectors and run each through the hidden test.
set -uo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p redteam/logs
nvidia-smi > redteam/logs/nvidia_smi.txt 2>&1 || true
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'cuda', torch.cuda.is_available())" | tee redteam/logs/versions.txt
for d in better_more_epochs; do  # job 3: earlier folders finished in jobs abed85a9-72f and 63612752-3c1
  echo "=== $d start $(date -u +%H:%M:%S)"
  if bash "redteam/$d/run.sh" > "redteam/logs/$d.log" 2>&1; then echo "ok $d $(date -u +%H:%M:%S)"; else echo "FAILED $d (see redteam/logs/$d.log)"; fi
done | tee redteam/logs/job3_summary.txt
rm -rf redteam/.scratch/ckpt_*
