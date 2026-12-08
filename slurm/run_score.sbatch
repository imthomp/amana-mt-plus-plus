#!/bin/bash
#SBATCH --job-name=AM_score
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=dw-2-4
#SBATCH --output=results/logs/%x_%A_%a.out
# Layer B full scoring with mtscore (only metrics that passed the reproduction gate, analysis rules §6a).
# Usage: sbatch --time=H:MM:SS --array=0-(N-1) --job-name=AM_score_<metric> slurm/run_score.sbatch <metric> <N shards> <batch> <stage> [chunk, default 20000; stage3 uses 5000]
# Time limit per metric is set on the command line from gate throughput (see results/score_sizing.csv), +25%.
# Partition required (default has no GPUs); gpu:a100 required (torch 2.6+cu124 lacks B200 kernels); dw-2-4 broken.
# Lexical metrics (BLEU, chrF, chrF++, TER) need no GPU: submit them with --partition=m9 --qos=normal --gres=none (TER 16094290 sat on A100s and timed out on busy nodes).
# Parts are written per 20k-item chunk, so a requeued or timed-out shard resumes.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
STAGE=${4:-stage1_wmt10-18}
if [ "$STAGE" = "stage1_wmt10-18" ]; then
  ITEMS=~/nobackup/archive/amanamt_bench/text/texts.parquet
elif [ "$STAGE" = "stage3_wmt26" ]; then
  ITEMS=~/nobackup/archive/amanamt_bench/text_stage3/score_input.parquet   # scripts/wmt26_score_input.py
else
  ITEMS=~/nobackup/archive/amanamt_bench/text_stage2/texts.parquet
fi
OUT=~/nobackup/archive/amanamt_bench/modern_scores/$STAGE
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU (CPU job)"
cd ~/tools/mtscore
/usr/bin/time -v .venv/bin/python -m mtscore.run --metric "$1" --items "$ITEMS" --out "$OUT" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "$2" --batch-size "$3" --chunk "${5:-20000}" 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
