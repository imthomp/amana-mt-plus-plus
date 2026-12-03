#!/bin/bash
#SBATCH --job-name=AM_metinv
#SBATCH --time=00:49:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=results/logs/AM_metinv_%j.out
# Metric-score inventory WMT09-19 (no human labels touched). Measured on the login node: WMT09+12
# in 123 s; WMT17-19 packages are far larger, so this limit is an estimate, not measured+25%.
# Record the real elapsed time here after the first run. Partition unspecified (ORC rules).
# 7th run 15968114 COMPLETED in 39:00 (limit now 49 min = +25%).
# 7th run (2026-12-02): rebuild after the "rank" exclusion fix (WMT10 SVM_rank/meteor-next-rank, WMT11 meteor-1.3-rank were dropped).
# 6th run 15963958 COMPLETED in 34:30, nothing skipped (final).
# 5th run 15962680 COMPLETED in 32:35 but skipped WMT11 Haitian Creole rows (htclean-en/htraw-en; now mapped to ht-en).
# 4th attempt 15962423 failed at 13:09 in WMT19 (plain-text files named .gz; opener now checks the gzip signature; all 182 .gz candidates verified).
# 3rd attempt 15962385 cancelled at once (pair check would have dropped WMT10 name-based pairs; fixed).
# 2nd attempt 15962269 failed at 4:40 in WMT17 (analysis file with a non-pair field; now excluded/skipped).
# First attempt (15961965) stalled walking ~29k files from the compute node (43 CPU-s in 13 min,
# <4 MB read); the file list is now built on the login node (`find <metrics_pkg_x> -type f`,
# ~10 s) and passed in via METRIC_FILELIST.
set -euo pipefail
cd ~/projects/amanamt-followup
PY=~/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
export METRIC_FILELIST=~/nobackup/archive/amanamt_bench/metric_pkg_files.txt
$PY -I scripts/metric_scores.py ~/nobackup/archive/wmt_raw/metrics_pkg_x ~/nobackup/archive/amanamt_bench
