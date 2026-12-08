#!/bin/bash
# Submit WMT26 (stage3) non-judge scoring, 5,000-item chunks (48 chunks). Isaac 2026-12-07: the 21 cheaper metrics
# now; CometKiwi-23-XXL, xCOMET-XL, xCOMET-XXL, xCOMET-XXL-QE held (~111 of ~145 A100-h).
# Per-shard limit = chunks/shard x (slowest WMT24/25 20k chunk / 4) x 1.25 + load (10 min GPU, 2 min CPU).
# Batch sizes = stage 2's (meta batch_size). Usage: bash slurm/submit_wmt26.sh
set -euo pipefail
cd "$(dirname "$0")/.."
N=48
sub() {  # metric batch max20k_s mem
  local m=$1 b=$2 mx=$3 mem=$4
  local per=$(( (mx + 3) / 4 ))
  local ns=$(( (N * per + 2399) / 2400 )); [ $ns -gt $N ] && ns=$N; [ $ns -lt 1 ] && ns=1
  local k=$(( (N + ns - 1) / ns ))
  local sec=$(( k * per * 5 / 4 + 600 ))
  local t=$(printf '%d:%02d:00' $((sec/3600)) $(( (sec%3600 + 59)/60 )))
  sbatch --parsable --job-name="AM_score_stage3_$m" --partition=cs --qos=cs --gres=gpu:a100:1 --mem="$mem" \
    --time="$t" --array=0-$((ns-1)) slurm/run_score.sbatch "$m" "$ns" "$b" stage3_wmt26 5000 | sed "s/^/$m $ns shards $t: /"
}
sub BERTScore 32 125 32G
sub MetricX-24-L-QE 16 241 32G
sub CometKiwi-22 240 370 32G
sub MetricX-24-L 16 404 32G
sub COMET-20-QE 135 504 32G
sub MetricX-24-XL-QE 16 531 32G
sub COMET-22 141 655 32G
sub BLEURT-20 169 673 32G
sub COMET-20 135 676 32G
sub MetricX-24-XL 16 1033 32G
sub UniTE 135 1113 32G
sub MetricX-24-XXL-QE 16 1311 32G
sub MetricX-23-QE-XL 16 1984 32G
sub MetricX-23-XL 16 2285 32G
sub MetricX-24-XXL 16 2442 32G
sub CometKiwi-23-XL 32 3024 32G
sub xCOMET-XL-QE 25 3134 32G
# Lexical on CPU (no GPU). TER parallel over 32 cores on m12.
for m in BLEU chrF chrF++; do
  b=$(case $m in BLEU) echo 5000;; chrF) echo 2500;; *) echo 2160;; esac)
  sbatch --parsable --job-name="AM_score_stage3_$m" --partition=m9 --qos=normal --gres=none -c4 --mem=16G \
    --time=0:20:00 slurm/run_score.sbatch "$m" 1 "$b" stage3_wmt26 5000 | sed "s/^/$m: /"
done
sbatch --parsable --job-name=AM_score_stage3_TER --partition=m12 --qos=normal --gres=none -c32 --mem=32G \
  --time=0:45:00 --export=ALL,MTSCORE_WORKERS=32 slurm/run_score.sbatch TER 1 127 stage3_wmt26 5000 | sed "s/^/TER: /"
