#!/bin/bash
#SBATCH --job-name=AM_pilotci
#SBATCH --time=00:55:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=results/logs/AM_pilotci_%j.out
# Bootstrap CIs for the pilot's full-label taus (WMT22 zh-en, development year). Measured on the
# login node: 3 boots in 10.9 s incl. loading, ~2.6 s per replicate; 1000 ~ 44 min; +25%.
# Partition left unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/pilot_crowd_ci.py ~/nobackup/archive/mtme/mt-metrics-eval-v2 1000
$PY scripts/render_proposal_macros.py
