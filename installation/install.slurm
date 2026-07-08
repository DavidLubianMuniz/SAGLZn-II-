#!/bin/bash
#SBATCH --job-name=install_masif_sh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=defaultPartition
#SBATCH --output=install_sh_out_%j.log
#SBATCH --error=install_sh_err_%j.log

bash $HOME/modern_masif/installation/install.sh

echo "Slurm finished."