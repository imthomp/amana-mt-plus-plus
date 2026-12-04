#!/bin/bash
#SBATCH --job-name=AM_buildtok
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/AM_buildtok_%j.out
# Build tokenizers 0.13.3 from source against the system OpenSSL (FIPS-compliant) for the official
# MetricX environment (google-research/metricx pins transformers 4.30.2, which needs tokenizers < 0.14;
# every such wheel bundles OpenSSL 1.0.2k, which aborts under FIPS). CPU only; first build, limit estimated.
set -euo pipefail
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "CPU job must not hold a GPU"; exit 1; }
module load rust/1.94.1-sln4sqb
export CARGO_HOME=~/nobackup/archive/cargo_home UV_CACHE_DIR=~/nobackup/archive/uv_cache
export CARGO_BUILD_JOBS=$SLURM_CPUS_PER_TASK TMPDIR=~/nobackup/archive/amanamt_bench/scratch_buildtok
mkdir -p "$CARGO_HOME" "$TMPDIR"
V=~/nobackup/archive/third_party/metricx_venv
rustc --version
# Compute nodes have no internet: sources, vendored crates (.cargo/config.toml) and build wheels were
# prefetched on a login node into ~/nobackup/archive/third_party/tokenizers_src/
SRC=~/nobackup/archive/third_party/tokenizers_src
/usr/bin/time -v uv pip install -p $V/bin/python --offline --no-index --find-links $SRC/wheels $SRC/tokenizers-0.13.3 2>&1 | tail -25
ls $V/lib/python3.11/site-packages/tokenizers* -d
ls $V/lib/python3.11/site-packages/tokenizers.libs 2>/dev/null && echo "WARNING: bundled libs present" || echo "no bundled libs (links system OpenSSL)"
$V/bin/python -I -c "import tokenizers; print('tokenizers', tokenizers.__version__, 'imports OK under FIPS')"
rm -rf "$TMPDIR"
