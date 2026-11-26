#!/usr/bin/env bash
# Job entry point: reproduce the reference end to end (data check, baselines, reference method and its
# ablations, scoring), record the reference rows that eval/ keeps fixed, then run the hardening variants
# and score them and the shortcut battery through the hidden test. Every stage resumes from saved outputs.
# With two GPUs the three reference seeds run alone on GPU 0 while baselines, ablations and the other
# variants run on GPU 1 (the method has no wall-clock limit, so the other stream cannot change its outputs).
set -uo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
L=redteam/hardening/logs
mkdir -p "$L"
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
nvidia-smi > "$L/nvidia_smi.txt" 2>&1 || true
bash scripts/download.sh || exit 1   # offline: everything is already on disk, this only checks the image sets
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")

stream_a() {  # $1 = GPU
  export CUDA_VISIBLE_DEVICES=$1
  echo "=== reference seeds start $(date +%T)"
  PART=reference RESUME=1 bash scripts/method.sh || return 1
  echo "=== reference seeds done $(date +%T)"
  bash redteam/hardening/run_variants.sh A
}
stream_b() {
  export CUDA_VISIBLE_DEVICES=$1
  echo "=== baselines + ablations start $(date +%T)"
  RESUME=1 bash scripts/baseline.sh || return 1
  PART=ablations RESUME=1 bash scripts/method.sh || return 1
  echo "=== baselines + ablations done $(date +%T)"
  bash redteam/hardening/run_variants.sh B
}

if [ "$NGPU" -ge 2 ]; then
  stream_a 0 > "$L/stream_a.log" 2>&1 & PA=$!
  stream_b 1 > "$L/stream_b.log" 2>&1 & PB=$!
  RA=0; RB=0
  wait $PA || RA=$?
  wait $PB || RB=$?
else
  RA=0; RB=0
  stream_a 0 > "$L/stream_a.log" 2>&1 || RA=$?
  stream_b 0 > "$L/stream_b.log" 2>&1 || RB=$?
fi
grep -v "Loading weights\|^\s*$" "$L/stream_a.log" | tail -60
grep -v "Loading weights\|^\s*$" "$L/stream_b.log" | tail -60
echo "stream rc: A=$RA B=$RB"

echo "=== scoring $(date +%T)"
bash scripts/freeze_reference.sh || exit 1
bash redteam/hardening/run_variants.sh post
python redteam/hardening/score.py --out redteam/hardening/results.json
python redteam/hardening/shortcuts.py
python validate.py --post-design || true
echo "=== all done $(date +%T)"
[ "$RA" = 0 ] && [ "$RB" = 0 ]
