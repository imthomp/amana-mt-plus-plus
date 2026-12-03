#!/bin/bash
#SBATCH --job-name=AM_gate
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=dw-2-4
#SBATCH --output=results/logs/AM_gate_%j.out
# mtscore reproduction gate (analysis rules §6a): each metric mtme already scored must reproduce mtme's
# segment scores (r >= .99) and system ranking before any full run. Arg 1 = comma-separated metrics.
# Partition required: the default partition has no GPUs; dw/dwmatrix = lab A100s (qos matrix).
# gpu:a100 is a real requirement: torch 2.6+cu124 has no B200 (sm_100) kernels. dw-2-4 fails CUDA init.
# Sizing: first run = 3 metrics (COMET-22, MetricX-24-L, BLEURT-20), limit is a generous first guess.
set -euo pipefail
cd ~/projects/amana-mt/amana-mt-plus-plus
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd ~/tools/mtscore
/usr/bin/time -v .venv/bin/python -m mtscore.gate --mtme ~/nobackup/archive/mtme/mt-metrics-eval-v2 \
  --out ~/projects/amana-mt/amana-mt-plus-plus/results/mtscore_gate.json --metrics "$1" 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
