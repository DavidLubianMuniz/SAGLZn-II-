#!/bin/bash
#SBATCH --job-name=generate_sub_datasets
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=generate_sub_datasets_out_%j.log
#SBATCH --error=generate_sub_datasets_err_%j.log

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate modern_masif

python $MODERN_MASIF_HOME/scripts/Utilities/generate_sub_datasets.py --random_state 42 --val_size 100 --test_size 100 --step 50 --max_train_size 500 --output_dir data/datasets/MaSIF_site/Reduced/ --root_dir data/data_preparation/r12.0_s200_mr1.7 --full_dataset_dir data/datasets/MaSIF_site/dataset.txt