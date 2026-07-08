import argparse
import os
from pathlib import Path
import random
from training.datasets.DatasetSite import DatasetSite
import pandas as pd
from sklearn.model_selection import train_test_split

def main(root_dir, full_dataset_dir, label_threshold, output_dir, val_size, test_size, step, max_train_size, random_state):
    os.makedirs(output_dir, exist_ok=True)

    with open(full_dataset_dir, 'r') as f:
        all_ids = [line.strip() for line in f if line.strip()]

    full_dataset = DatasetSite(root_dir, all_ids, threshold=label_threshold)

    valid_data = full_dataset.get_proteins_labels()  # [(prot_id, label), ...]
    
    if len(valid_data) == 0:
        raise ValueError("No valid proteins found.")
    
    ids    = [p[0] for p in valid_data]
    labels = [p[1] for p in valid_data]

    pos_count = sum(1 for l in labels if l == 1)
    print(f"Obtained {len(ids)} valid proteins | Positives: {pos_count} ({pos_count / len(ids):.1%}) | Negatives: {len(ids) - pos_count} ({(len(ids) - pos_count) / len(ids):.1%})")

    train_pool_ids, temp_ids, train_pool_labels, temp_labels = train_test_split(
        ids, labels, test_size=val_size + test_size, stratify=labels, random_state=random_state
    )

    val_ids, test_ids, val_labels, test_labels = train_test_split(
        temp_ids, temp_labels, test_size=test_size, stratify=temp_labels, random_state=random_state
    )

    with open(f"{args.output_dir}/val.txt", 'w') as f:
        f.write('\n'.join(val_ids) + '\n')
    with open(f"{args.output_dir}/test.txt", 'w') as f:
        f.write('\n'.join(test_ids) + '\n')

    val_pos  = sum(1 for l in val_labels if l == 1)
    test_pos = sum(1 for l in test_labels if l == 1)
    print(f"Val size: {len(val_ids)} | Positives: {val_pos} | Negatives: {len(val_ids) - val_pos}")
    print(f"Test size: {len(test_ids)} | Positives: {test_pos} | Negatives: {len(test_ids) - test_pos}")

    train_pool_pairs = list(zip(train_pool_ids, train_pool_labels))
    pos_pool = [p for p in train_pool_pairs if p[1] == 1]
    neg_pool = [p for p in train_pool_pairs if p[1] == 0]

    print(f"Train pool: {len(train_pool_pairs)} total (pos {len(pos_pool)}, neg {len(neg_pool)})")

    random.seed(random_state)

    for train_size in range(step, min(max_train_size, len(train_pool_pairs)) + 1, step):
        target_per_class = train_size // 2

        pos_sample = random.sample(pos_pool, min(len(pos_pool), target_per_class)) if pos_pool else []
        actual_per_class = min(len(pos_sample), target_per_class, len(neg_pool))

        neg_sample = random.sample(neg_pool, actual_per_class) if neg_pool else []

        balanced_pairs = pos_sample + neg_sample
        random.shuffle(balanced_pairs)

        balanced_ids = [p[0] for p in balanced_pairs]
        pos_count = len(pos_sample)

        with open(f"{args.output_dir}/train_{train_size}.txt", 'w') as f:
            f.write('\n'.join(balanced_ids) + '\n')

        print(f"train_{train_size:4d}.txt generated with {len(balanced_ids)} proteins | Positives: {pos_count} | Negatives: {len(balanced_ids)-pos_count})")

    print(f"\nSplits generated in {args.output_dir}/: val.txt, test.txt, trains...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate sub-datasets with progressive train sizes for scaling experiments.")
    parser.add_argument(
        "--root_dir", 
        type=str, 
        required=True, 
        help="Base directory with precomputed data (e.g., /data/data_preparation/r12.0_s200_mr1.7/)"
    )

    parser.add_argument(
        "--full_dataset_dir", 
        type=str, 
        required=True, 
        help="Path to the full dataset.txt file containing all protein IDs"
    )

    parser.add_argument(
        "--label_threshold", 
        type=int, default=5, 
        help="Threshold of binding vertices for positive label"
    )

    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./scaling_splits", 
        help="Directory to save .txt splits"
    )

    parser.add_argument(
        "--val_size", 
        type=int, 
        default=100, 
        help="Fixed size of validation set"
    )

    parser.add_argument(
        "--test_size", 
        type=int, 
        default=100, 
        help="Fixed size of test set"
    )

    parser.add_argument(
        "--step", 
        type=int, 
        default=50, 
        help="Increment of train size (e.g., 50, 100, ...)"
    )

    parser.add_argument(
        "--max_train_size", 
        type=int, 
        default=2000, 
        help="Maximum train size to generate"
    )

    parser.add_argument(
        "--random_state", 
        type=int, 
        default=42,
        help="Seed for reproducibility"
    )

    args = parser.parse_args()

    root_dir = os.path.join(os.environ.get("MODERN_MASIF_HOME"), args.root_dir) if not os.path.isabs(args.root_dir) else args.root_dir
    full_dataset_dir = os.path.join(os.environ.get("MODERN_MASIF_HOME"), args.full_dataset_dir) if not os.path.isabs(args.full_dataset_dir) else args.full_dataset_dir  

    main(root_dir, full_dataset_dir, args.label_threshold, args.output_dir, args.val_size, args.test_size, args.step, args.max_train_size, args.random_state)