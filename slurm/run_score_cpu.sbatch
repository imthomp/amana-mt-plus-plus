#!/bin/bash
#SBATCH --job-name=AM_score
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --output=results/logs/%x_%A_%a.out
# Layer B full scoring with mtscore (only metrics that passed the reproduction gate, analysis rules §6a).
# Usage: sbatch --time=H:MM:SS --array=0-(N-1) --job-name=AM_score_<metric> slurm/run_score.sbatch <metric> <N shards> <batch> <stage>
# Time limit per metric is set on the command line from gate throughput (see results/score_sizing.csv), +25%.
# CPU only (lexical metrics): no partition, no gres.
# Parts are written per 20k-item chunk, so a requeued or timed-out shard resumes.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
STAGE=${4:-stage1_wmt10-18}
ITEMS=~/nobackup/archive/amanamt_bench/text/texts.parquet
OUT=~/nobackup/archive/amanamt_bench/modern_scores/$STAGE
mkdir -p "$OUT"
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "CPU job must not hold a GPU"; exit 1; }
cd ~/tools/mtscore
/usr/bin/time -v .venv/bin/python -m mtscore.run --metric "$1" --items "$ITEMS" --out "$OUT" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "$2" --batch-size "$3" 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
