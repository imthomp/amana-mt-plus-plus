#!/bin/bash
#SBATCH --job-name=AM_rrtime
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=results/logs/AM_rrtime_%j.out
# Sizing run for rr_reliability.py (the full run's limit = measured + 25%). Estimate only: the
# 2026-12-02 login test did WMT12+13 with 5 splits/5 boots in 93 s and 1.5 GB.
# Pass 1: no resampling (load + cell build cost). Pass 2: 10 splits / 10 boots (per-draw slope).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
B=~/nobackup/archive/amanamt_bench
Y=2009,2011,2012,2013,2014,2015,2016
for args in "0 0" "10 10"; do
  t0=$(date +%s)
  /usr/bin/time -v $PY -I scripts/rr_reliability.py $B/early_judgments.csv.gz $B/metric_scores $args $Y _timing 2>&1 \
    | grep -E "year .* done|Maximum resident|Elapsed" 
  echo "PASS nsplit/nboot=$args seconds=$(( $(date +%s) - t0 ))"
done
rm -f results/rr_split_half_timing.csv results/rr_cross_pool_timing.csv
