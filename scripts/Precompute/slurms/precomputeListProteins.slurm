#!/bin/bash
#SBATCH --job-name=precompute_proteins
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=950G
#SBATCH --time=12:00:00
#SBATCH --partition=defaultPartition
#SBATCH --output=precompute_out_%j.log
#SBATCH --error=precompute_err_%j.log

tr -d '\r' < "$0" > "$0.tmp" && mv "$0.tmp" "$0" || true

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate modern_masif

# --zn-surface-features-v2 computes the new Zn v2 channels:
# strict Lewis, N/O/S densities, specificity ratio, C-alpha compactness and
# CHED constellation score. To compute real AAindex channels too, add:
# --zn-v2-aaindex-path /path/to/aaindex1

python $MODERN_MASIF_HOME/scripts/Precompute/precomputeProtein.py \
  -f $MODERN_MASIF_HOME/data/datasets/Zn/train.txt \
  --output-root $MODERN_MASIF_HOME/data/data_preparation \
  --max-shape-index 1000 \
  --sweep \
  --patch-radii 6.0 \
  --mesh-range 1.0 2.0 0.5 \
  --patch-subsamples fps:3 poisson:4.0 \
  --zn \
  --zn-surface-features-v2 \
  --num-workers 64 \
  --compute-stats data/datasets/Zn/train.txt

python $MODERN_MASIF_HOME/scripts/Precompute/precomputeProtein.py \
  -f $MODERN_MASIF_HOME/data/datasets/Zn/val.txt \
  --output-root $MODERN_MASIF_HOME/data/data_preparation \
  --max-shape-index 1000 \
  --sweep \
  --patch-radii 6.0 \
  --mesh-range 1.0 2.0 0.5 \
  --patch-subsamples fps:3 poisson:4.0 \
  --zn \
  --zn-surface-features-v2 \
  --num-workers 64

echo "Precomputation finished"
