#!/bin/bash
#SBATCH --job-name=AM_textbuild_mtme
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --output=results/logs/AM_textbuild_mtme_%j.out
# Stage-2 text table (WMT19-25 from mt-metrics-eval). CPU only. Never reads human-scores/.
# Time: 6:06 measured (16090954, failed at the check) + offsets; limit 12 min.
set -euo pipefail
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "CPU job must not hold a GPU"; exit 1; }
MTME=~/nobackup/archive/mtme/mt-metrics-eval-v2
/usr/bin/time -v ~/projects/amana-mt/amana-mt/.venv/bin/python scripts/mtme_std_refs.py \
  ~/nobackup/archive/third_party/mtme_meta/meta_info.py results/mtme_std_refs.json
/usr/bin/time -v ~/projects/amana-mt/amana-mt/.venv/bin/python scripts/textbuild_mtme.py \
  "$MTME" results/mtme_std_refs.json ~/nobackup/archive/amanamt_bench 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
