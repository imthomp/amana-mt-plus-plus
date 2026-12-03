#!/bin/bash
#SBATCH --job-name=AM_audit
#SBATCH --time=00:15:20
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=results/logs/AM_audit_%j.out
# Unit tests, then the data audit and the join check on the built tables. Run after every rebuild.
# First run 15968115: 12:16 (failed on E1/E3, since fixed); limit = +25%.
# Record measured time here and tighten to +25%. Partition unspecified (ORC rules).
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
B=~/nobackup/archive/amanamt_bench
$PY -m pytest -q
$PY -I scripts/join_check_early.py $B/early_judgments.csv.gz $B/metric_scores > /dev/null
$PY -I scripts/audit_bench.py $B
