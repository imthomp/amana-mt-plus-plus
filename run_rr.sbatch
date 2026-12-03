#!/bin/bash
#SBATCH --job-name=AM_rrrel
#SBATCH --time=00:42:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --output=results/logs/AM_rrrel_%j.out
# RR split-half reliability + researcher-vs-crowd (WMT09, 11-16), 200 splits / 1,000 bootstraps.
# Sized from AM_rrtime 15971010: load/cells 330 s; +14 s per 10 splits + 10 boots; peak 2.2 GB.
# Run 15971228 COMPLETED in 00:10:36.
# 2026-12-02: WMT10 added (8 pairs x 2 pools); limit kept (previous run 10:36).
# Upper bound 330 + 1.4 s x 1,200 draws = ~34 min; limit = +25%. Outputs are rewritten after each
# year, so a timeout keeps finished years. Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
B=~/nobackup/archive/amanamt_bench
$PY -I scripts/rr_reliability.py $B/early_judgments.csv.gz $B/metric_scores 200 1000
