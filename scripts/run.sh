#!/usr/bin/env bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
python validate.py --compare
