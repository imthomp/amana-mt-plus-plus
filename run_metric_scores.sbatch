#!/bin/bash
#SBATCH --job-name=AM_metinv
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=results/logs/AM_metinv_%j.out
# Metric-score inventory WMT09-19 (no human labels touched). Measured on the login node: WMT09+12
# in 123 s; WMT17-19 packages are far larger, so this limit is an estimate, not measured+25%.
# Record the real elapsed time here after the first run. Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/metric_scores.py ~/nobackup/archive/wmt_raw/metrics_pkg_x ~/nobackup/archive/amanamt_bench
