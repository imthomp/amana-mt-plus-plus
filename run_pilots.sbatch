#!/bin/bash
#SBATCH --job-name=AM_pilots
#SBATCH --partition=m9
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/home/it238/projects/amanamt-followup/results/logs/AM_pilots_%j.out
set -euo pipefail
cd /home/it238/projects/amanamt-followup
PY=/home/it238/projects/multilingual-mqm-benchmark/multilingual-mqm-benchmark/.venv/bin/python
MT=/home/it238/nobackup/archive/mtme/mt-metrics-eval-v2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo "== data counts"; $PY scripts/data_counts.py $MT /home/it238/nobackup/archive/wmt26_humeval/annotations.json
echo "== tau*"; $PY scripts/pilot_tau_star.py $MT
echo "== exchange rate"; $PY scripts/pilot_exchange_rate.py $MT
echo "== llm cost"; $PY scripts/llm_cost_estimate.py $MT /home/it238/nobackup/archive/wmt26_humeval/annotations.json
echo DONE
