#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate modern_masif

python "$MODERN_MASIF_HOME/scripts/Train/experiment.py" \
  --config "$MODERN_MASIF_HOME/scripts/Train/experiments/pooling/topk_ratio_sweep.yaml" \
  --stop
