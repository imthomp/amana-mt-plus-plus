#!/bin/bash
#SBATCH --job-name=AM_shwmt19
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=results/logs/AM_shwmt19_%j.out
# Split-half reliability + cross-campaign agreement, WMT19 DA (benchmark year, not held back).
# Actual: 5:50 (job 15962629). Measured on the login node: 5 splits x 18 cells + 5 cross boots = 22 CPU-s incl. ~10 s loading,
# ~0.13 s per split-cell; 200 splits x 18 cells ~ 8 min, 1000 cross boots ~ 1-2 min; +25%.
# Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/split_half.py ~/nobackup/archive/amanamt_bench/da_judgments.csv.gz ~/nobackup/archive/mtme/mt-metrics-eval-v2 200 1000
