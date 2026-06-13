#!/usr/bin/env bash
set -euo pipefail

cd /home/user

scripts/evaluate.sh
python validate.py --compare
