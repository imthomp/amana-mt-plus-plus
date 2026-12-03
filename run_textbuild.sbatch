#!/bin/bash
#SBATCH --job-name=AM_textbuild
#SBATCH --time=00:34:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=results/logs/AM_textbuild_%j.out
# CPU only: no --gres, so no GPU is allocated (Isaac 2026-12-03: must not hold a GPU others could use).
# Text table for Layer B scoring (scripts/textbuild.py). Arg 1 = comma-separated years.
# Sized from AM_textbuild 15987586 (WMT12 only: 1:10, 270 MB, 49k judged items); full WMT10-18 ~1.1M items -> ~27 min; limit +25%.
set -euo pipefail
cd ~/projects/amana-mt/amana-mt-plus-plus
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "unexpected GPU allocation"; exit 1; }
PY=~/projects/amana-mt/amana-mt/.venv/bin/python
/usr/bin/time -v $PY -I scripts/textbuild.py ~/nobackup/archive/amanamt_bench ~/nobackup/archive/wmt_raw/outputs_x "${1:-2010,2011,2012,2013,2014,2015,2016,2017,2018}" 2>&1 | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
