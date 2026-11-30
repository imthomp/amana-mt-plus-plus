#!/bin/bash
#SBATCH --job-name=AM_power
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=results/logs/AM_power_%j.out
# RQ3 precision simulation on WMT23 en-de (development year only). Measured: 10 boots ~6 s;
# 2000 boots x 6 cells ~15 min; time = measured + 25%. Partition left unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY scripts/power_sim.py ~/nobackup/archive/wmt_raw ~/nobackup/archive/mtme/mt-metrics-eval-v2 2000
$PY scripts/render_proposal_macros.py
