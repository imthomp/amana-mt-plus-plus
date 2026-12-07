#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --job-name=AM_bertscore_gate
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=dw-2-4
# GPU required (bert_score runs on cuda; the default partition has no GPUs); A100 like every other metric.
#SBATCH --output=results/logs/%x_%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
bench=~/nobackup/archive/amanamt_bench
~/tools/mtscore/.venv/bin/python scripts/bertscore_gate.py \
    "$bench/text_stage2/texts.parquet" results/bertscore_gate.json
