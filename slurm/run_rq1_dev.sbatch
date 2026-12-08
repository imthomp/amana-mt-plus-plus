#!/bin/bash
#SBATCH --job-name=AM_rq1dev
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=results/logs/AM_rq1dev_%j.out
# RQ1 cells on development years WMT20-23 (no WMT24-26 label is read). Measured on the login
# node: 5 boots x 16 cells = 25 CPU-s incl. loading, i.e. ~2.5-3 s per replicate over all cells;
# 1000 boots ~ 45-50 min (actual: 37:43, job 15885969); time = measured + 25%. Partition left unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amana-mt/amana-mt-plus-plus
# Extra args pass through: --layer A|B --stat spearman_flat|acc_eq|acc_untied (Layer B needs the mtscore venv for
# the metric registry, and ~20 GB for the score tables). Layer B smoke (20 boots): 0-2 s per cell.
PY=~/tools/mtscore/.venv/bin/python
$PY -I scripts/rq1_cells.py ~/nobackup/archive/wmt_raw ~/nobackup/archive/mtme/mt-metrics-eval-v2 1000 "$@"
