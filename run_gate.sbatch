#!/bin/bash
#SBATCH --job-name=AM_gate
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=dw-2-4
#SBATCH --output=results/logs/AM_gate_%j.out
# mtscore reproduction gate (analysis rules §6a): each metric mtme already scored must reproduce mtme's
# segment scores (r >= .99) and system ranking before any full run. Arg 1 = comma-separated metrics.
# Partition required: the default partition has no GPUs; dw/dwmatrix = lab A100s (qos matrix).
# gpu:a100 is a real requirement: torch 2.6+cu124 has no B200 (sm_100) kernels. dw-2-4 fails CUDA init.
# Sized from AM_gate 15989668 (COMET-22 + BLEURT-20: 2:46, ~1 min per small metric, 5.5 GB RSS).
# Full gate (20 metrics) adds unmeasured XXL loads (~43 GB fp32): 1:30 limit; results are written after
# every metric, so a timeout loses nothing. 96G RAM because checkpoints load through CPU memory.
set -euo pipefail
cd ~/projects/amana-mt/amana-mt-plus-plus
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd ~/tools/mtscore
/usr/bin/time -v .venv/bin/python -m mtscore.gate --mtme ~/nobackup/archive/mtme/mt-metrics-eval-v2 \
  --out ~/projects/amana-mt/amana-mt-plus-plus/results/mtscore_gate.json --metrics "$1" 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
