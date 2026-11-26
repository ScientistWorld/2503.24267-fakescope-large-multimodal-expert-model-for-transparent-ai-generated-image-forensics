#!/usr/bin/env bash
# Red-team job: retrain variants / seeds / brute-force detectors and run each through the hidden test.
set -uo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p redteam/logs
nvidia-smi > redteam/logs/nvidia_smi.txt 2>&1 || true
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'cuda', torch.cuda.is_available())" | tee redteam/logs/versions.txt
for d in ref_seeds weak_argmax weak_blind weak_less_training better_more_data better_patch_tokens bruteforce_linear_probe bruteforce_pixel_stats shortcut_regenerated_testset; do
  echo "=== $d start $(date -u +%H:%M:%S)"
  if bash "redteam/$d/run.sh" > "redteam/logs/$d.log" 2>&1; then echo "ok $d $(date -u +%H:%M:%S)"; else echo "FAILED $d (see redteam/logs/$d.log)"; fi
done | tee redteam/logs/job_summary.txt
rm -rf redteam/.scratch/ckpt_*
