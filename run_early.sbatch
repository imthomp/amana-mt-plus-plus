#!/bin/bash
#SBATCH --job-name=AM_early
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=results/logs/AM_early_%j.out
# Rebuild early_judgments.csv.gz (+ wmt10_segmap.csv) from the WMT06-16 releases. First run as a
# job: limit is an estimate; record the measured time here and tighten to +25%. The table is
# written to a temp file and renamed, so concurrent readers never see a partial table.
# Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
$PY -I scripts/early_wmt.py ~/nobackup/archive/wmt_raw/wmt_early_x ~/nobackup/archive/amanamt_bench > /dev/null
