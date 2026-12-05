#!/bin/bash
#SBATCH --job-name=AM_judge_gate
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --partition=cs2
#SBATCH --qos=cs
#SBATCH --gres=gpu:h100:2
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/AM_judge_gate_%j.out
# LLM-judge reproduction check (analysis rules §6a): our WMT26 GEMBA-ESA runner (mtscore.judge) vs the WMT26
# organisers' no-thinking Gemma 4 / Qwen 3.6 baselines on 600 WMT26 rows (mtscore.judge_gate). Gemma-4-12B
# has no organiser baseline and runs for throughput/null-rate only. 2 x H100: Qwen3.6-35B-A3B is 72 GB in
# bf16 and needs tensor parallelism; everything runs at tp=2 for one setup. Time: first run, estimate.
# Partition required: GPU job; cs2 H100 chosen by --test-only (compare dw/dwmatrix A100 before resubmitting).
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
S=~/nobackup/archive/amanamt_bench/scratch_judge_$SLURM_JOB_ID; mkdir -p $S
export TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor
V=~/nobackup/archive/amanamt_bench/venv_vllm/bin/python
export PATH="$(dirname "$V"):${PATH}"
G=~/nobackup/archive/amanamt_bench/judge_gate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for M in ${1:-Gemma-4-31B-QE Gemma-4-31B Qwen3.6-35B-A3B-QE Qwen3.6-35B-A3B Gemma-4-12B-QE Gemma-4-12B}; do
  echo "== $M $(date +%T)"
  /usr/bin/time -f "%e s wall, %M KB maxrss" $V -m mtscore.judge --metric $M --items $G/items_wmt26_sample.parquet \
    --out $G/scores --tp 2 --max-model-len 16384 || echo "FAILED $M"
done
$V -m mtscore.judge_gate compare --data ~/nobackup/archive/wmt26_mteval_data --items $G/items_wmt26_sample.parquet \
  --scores $G/scores --out results/judge_gate_wmt26.json
rm -rf $S
