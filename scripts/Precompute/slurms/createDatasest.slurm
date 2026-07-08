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

conda init
conda activate modern_masif

python $MODERN_MASIF_HOME/scripts/Precompute/createDataset.py --output_dir ./test/ --work_dir ./tmp/ --target_total 450 --workers 60 --query_batch_size 1000 --coordination_distance 3.0 --mi
n_coordinating_residues 3 --min_zn_occupancy 0.5 --surface_zn_distance 4.0 --zn_site_radius 6.0 --coord_atom_site_radius 4.0 --max_valid_surface_zn_sites 3 --min_positive_vertices 10 --min_positive_vertex_r
atio 0.0005 --max_positive_vertex_ratio 0.2 --max_positive_components 5 --min_largest_component_fraction 0.25 --negative_text_filter --reject_interchain_sites --train_fraction 0.33 --val_fraction 0.33 --out
put_unit chain --resume

echo "Precomputation finished"