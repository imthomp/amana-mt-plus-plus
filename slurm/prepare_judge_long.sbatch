#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=AM_prepare_judge_long
#SBATCH --output=results/logs/%x_%j.out
set -euo pipefail
bench=~/nobackup/archive/amanamt_bench
cache=$bench/judge_time/hf/hub
mkdir -p "$cache"
for repo in models--google--gemma-4-31B-it models--google--gemma-4-12B-it models--Qwen--Qwen3.6-35B-A3B; do
    rsync -a --partial "$HOME/.cache/huggingface/hub/$repo" "$cache/"
done
~/tools/mtscore/.venv/bin/python scripts/judge_time_items.py "$bench" --long-pilot
