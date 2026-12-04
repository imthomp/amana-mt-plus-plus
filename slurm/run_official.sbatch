#!/bin/bash
#SBATCH --job-name=AM_official
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --partition=dw,dwmatrix
#SBATCH --qos=matrix
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=dw-2-4
#SBATCH --output=results/logs/AM_official_%j.out
# Official-code check (analysis rules §6a, pre-freeze correction 2026-12-03): our scores vs the developers'
# released inference code (google-research/metricx at the pinned commit; unbabel-comet comet-score) on the
# gate sample, for metrics whose mtme entries are other checkpoints.
# Usage (from the repo root): sbatch --time=H:MM:SS slurm/run_official.sbatch <metric,metric,...>
# Time: first run is an estimate (official code runs at batch size 1, not yet measured); re-size from the log.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
TP=~/nobackup/archive/third_party
SCRATCH=~/nobackup/archive/amanamt_bench/scratch_official_$SLURM_JOB_ID
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd ~/tools/mtscore
/usr/bin/time -v .venv/bin/python -m mtscore.official --metrics "$1" \
  --gate-json ~/projects/amana-mt/amana-mt-plus-plus/results/mtscore_gate.json \
  --mtme ~/nobackup/archive/mtme/mt-metrics-eval-v2 \
  --metricx-repo $TP/metricx --metricx-python $TP/metricx_venv/bin/python --scratch "$SCRATCH" 2>&1 \
  | grep -v -E "^\s+(Page|Volun|Invol|Swaps|File|Socket|Signals|Average|Major|Minor|Exit|Percent|System time|User time)"
rm -rf "$SCRATCH"
