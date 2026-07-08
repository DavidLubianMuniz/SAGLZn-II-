#!/bin/bash
#SBATCH --job-name=masif_mil_test
#SBATCH --cpus-per-task=64
#SBATCH --mem=300G
#SBATCH --time=10:00:00
#SBATCH --output=test_out_%j.log
#SBATCH --error=test_err_%j.log

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate modern_masif

python $MODERN_MASIF_HOME/scripts/Test/test_site.py -i 50_2convs_150epochs -d $MODERN_MASIF_HOME/data/datasets/MaSIF_site/Reduced/val.txt --data_dir $MODERN_MASIF_HOME/data/data_preparation/r12.0_s200_mr1.7/ --device cpu