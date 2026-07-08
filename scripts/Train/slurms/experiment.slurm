#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate modern_masif

exec python -u "$MODERN_MASIF_HOME/scripts/Train/experiment.py" \
  --config "$MODERN_MASIF_HOME/scripts/Train/experiments/pooling/topk_ratio_sweep.yaml" \
  --high-concurrency-safe-mode \
  --torch-num-interop-threads-per-process 1 \
  --enable-watchdog \
  --resume
