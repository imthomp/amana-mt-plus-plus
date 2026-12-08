#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:35:00
#SBATCH --output=results/logs/%x_%j.out
# Judge timing run (metric plan step 3): one judge model on the 2,000-unit stage-2 sample
# (scripts/judge_time_items.py), one 2,000-item chunk, to size the full runs. Settings = the passed gate
# (results/judge_gate_wmt26.json): Qwen tp=2; Gemma tp=1; Gemma-4-31B max-model-len 8192.
# Usage: sbatch --job-name=AM_judgetime_<M> --gres=gpu:a100:<tp> --mem=<..> --partition=... slurm/run_judge_time.sbatch <metric>
# Time: gate runs took 3-9 min per model on 600 items incl. load; 2,000 items estimated <= 25 min (+25%).
set -euo pipefail
M=$1
if [[ "$M" == all-long ]]; then
  models=(Gemma-4-31B Gemma-4-31B-QE Gemma-4-12B Gemma-4-12B-QE Qwen3.6-35B-A3B Qwen3.6-35B-A3B-QE)
  M=${models[${SLURM_ARRAY_TASK_ID:?}]}
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
S=~/nobackup/archive/amanamt_bench/scratch_judge_$SLURM_JOB_ID; mkdir -p $S
export TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}   # before XDG_CACHE_HOME (job 16099553)
export FLASHINFER_WORKSPACE_BASE=$S XDG_CACHE_HOME=$S/xdg
V=~/nobackup/archive/amanamt_bench/venv_vllm/bin/python
export PATH="$(dirname "$V"):${PATH}"
T=~/nobackup/archive/amanamt_bench/judge_time
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
TP=$(case $M in Qwen*) echo 2;; *) echo 1;; esac)
MML=$(case $M in Gemma-4-31B*) echo 8192;; *) echo 16384;; esac)
ITEMS=$T/items.parquet
OUT=$T/scores
case ${2:-main} in
  main) ;;
  long)
    TP=2
    MML=$(case $M in Qwen*) echo 49152;; *) echo 32768;; esac)
    ITEMS=$T/items_long.parquet
    OUT=$T/scores_long
    export HF_HOME=$T/hf
    ;;
  main-tp2)   # throughput check (2026-12-07): same settings as main but tp=2, own output dir
    TP=2
    OUT=$T/scores_tp2
    export HF_HOME=$T/hf
    ;;
  *) echo "expected main, main-tp2 or long" >&2; exit 2;;
esac
/usr/bin/time -f "%e s wall, %M KB maxrss" "$V" -m mtscore.judge --metric "$M" --items "$ITEMS" \
  --out "$OUT" --chunk 2000 --tp "$TP" --max-model-len "$MML"
rm -rf $S
