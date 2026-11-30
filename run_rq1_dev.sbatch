#!/bin/bash
#SBATCH --job-name=AM_rq1dev
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=results/logs/AM_rq1dev_%j.out
# RQ1 cells on development years WMT20-23 (no WMT24-26 label is read). Measured on the login
# node: 5 boots x 16 cells = 25 CPU-s incl. loading, i.e. ~2.5-3 s per replicate over all cells;
# 1000 boots ~ 45-50 min (actual: 37:43, job 15885969); time = measured + 25%. Partition left unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/rq1_cells.py ~/nobackup/archive/wmt_raw ~/nobackup/archive/mtme/mt-metrics-eval-v2 1000
