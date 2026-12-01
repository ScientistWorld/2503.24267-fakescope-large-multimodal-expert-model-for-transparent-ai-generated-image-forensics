#!/usr/bin/env bash
# Job entry point (one GPU, everything sequential, so nothing else runs beside the reference runs).
# Reproduces the reference end to end (data check, reference method and its ablations, baselines),
# records the reference rows that eval/ keeps fixed, then runs the hardening variants and scores them and
# the shortcut battery through the hidden test. Every stage resumes from saved outputs, in priority order:
# a job cut short keeps what it finished, and rerunning this script continues from there.
set -uo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
L=redteam/hardening/logs
mkdir -p "$L"
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
nvidia-smi > "$L/nvidia_smi.txt" 2>&1 || true
bash scripts/download.sh || exit 1   # offline: everything is already on disk, this only checks the image sets

FAILED=""
stage() {  # name, command...  (full output in $L/<name>.log, progress bars dropped from stdout)
  local name=$1; shift
  echo "=== $name start $(date +%T)"
  "$@" 2>&1 | tee -a "$L/$name.log" | { grep --line-buffered -v "Loading weights\|it/s\]" || true; }
  local rc=${PIPESTATUS[0]}
  echo "=== $name done rc=$rc $(date +%T)"
  [ "$rc" = 0 ] || FAILED="$FAILED $name"
}
export RESUME=1
stage reference  env PART=reference bash scripts/method.sh       # 3 seeds + argmax ablation
stage baselines  bash scripts/baseline.sh                         # random, CLIP linear probe
stage variants_A bash redteam/hardening/run_variants.sh A        # augmentation, LMM-vision probe, 20% data, 1 epoch
stage ablations  env PART=ablations bash scripts/method.sh       # zero-shot LMM, absolute-only x3
stage freeze     bash scripts/freeze_reference.sh                 # reference rows -> eval/{train,test}/reference_runs
stage variants_B bash redteam/hardening/run_variants.sh B        # train-on-dev shortcut
stage variants_A2 bash redteam/hardening/run_variants.sh A2      # augmentation, seeds 1 and 2
stage variants_E bash redteam/hardening/run_variants.sh E        # 4 epochs

echo "=== scoring $(date +%T)"
stage post       bash redteam/hardening/run_variants.sh post
stage score      python redteam/hardening/score.py --out redteam/hardening/results.json
stage shortcuts  python redteam/hardening/shortcuts.py
python validate.py --post-design || true
echo "=== all done $(date +%T); failed stages:${FAILED:- none}"
[ -z "$FAILED" ]
