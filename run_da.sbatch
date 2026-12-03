#!/bin/bash
#SBATCH --job-name=AM_dasplit
#SBATCH --time=00:34:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --output=results/logs/AM_dasplit_%j.out
# DA split-half (WMT16-18) + crowd-vs-researcher, 200 splits / 1,000 bootstraps.
# Sized from AM_dashtime 15972551: load/cells 145 s; +15 s per 10 splits + 10 boots; peak 1.5 GB.
# Upper bound (every draw costs as much as one split + one boot) 145 + 1.5 s x 1,000 = ~27.5 min;
# limit = +25%. Outputs are rewritten after each year. Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/da_split_half.py ~/nobackup/archive/amanamt_bench 200 1000
