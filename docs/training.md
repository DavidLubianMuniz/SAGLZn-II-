# NNAF Training

This document describes how to train models with NNAF.

## Entry points

Single training run from a YAML config:

```bash
python scripts/train/train.py --config configs/train/default.yaml
```

Override values from the command line:

```bash
python scripts/train/train.py --config configs/train/default.yaml --run-id my_experiment --seed 42 --lr 0.0003 --batch-size 32
```

## Configuration

The training config is a YAML file with sections for data, model, optimization,
and logging. See `configs/train/default.yaml` for the full schema.

Key sections:
- **Data**: preprocessed_root, train_list, val_list, test_list, features, patch_label, drop_last
- **Model**: architecture choice, CNN params, pooler choice
- **Optimization**: learning rate, weight decay, epochs, early stopping
- **Logging**: log_every_n_steps, log_every_n_epochs, checkpoint_metric

The default `batch_size` is `32` proteins per batch, matching the documented
modern_masif experiment default. This is not the number of patches; each protein
is kept as an independent MIL bag and processed one protein at a time on GPU.

## Loss function

The training objective follows `modern_masif`: the model is trained with **bag
BCE**, binary cross-entropy on per-protein predictions. The training batch does
not contain patch-level ground truth.

Important rules:
- Patch labels are never used to compute the training loss.
- Bag labels are loaded from the protein list or `metadata.json` / `protein_summary.json`.
- Training fails if a protein-level `binary_label` is missing; it does not infer the bag label from patch labels.
- `patch_loss_weight` must remain `0.0`. Any non-zero value raises an error before training starts.
- Patch labels may still be used in validation/test metrics to audit localization quality, but not during optimization.

This matters because MIL models should normally learn instance evidence through
the bag objective and the pooler. A hidden patch-level loss would leak spatial
ground truth and no longer match the intended MIL setting.

## Modern MaSIF parity

The default FeatExpert path mirrors the working `modern_masif`
`MILSFeatureExpertMLP` architecture:
- the CNN evaluates polar Gaussian descriptors for several rotations and uses max pooling over rotations;
- separated models return one embedding per feature, with shape `(patch, feature, emb_dim)`;
- FeatExpert applies one expert MLP per feature and a gate over the concatenated feature embeddings;
- `pooler_mode: direct` pools instance logits directly for top-k/max/mean/LSE;
- `pooler_mode: attention` computes attention from embeddings and pools instance logits;
- the temperature is a learnable parameter and is applied to the bag logit after pooling.
- `drop_last` is `false`, so no proteins are silently discarded at the end of an epoch.
- train dataloaders omit `patch_labels`; validation/test dataloaders include them only for reporting patch-level metrics.

The primary logged metric names also match modern_masif:
`train_loss`, `val_loss`, `train_auroc`, `val_auroc`, `train_accuracy`,
`val_accuracy`, `train_recall`, `val_recall`, `train_precision`,
`val_precision`, `train_f1`, `val_f1`, `train_kappa`, and `val_kappa`.
NNAF still writes the more explicit `train/bag_*`, `val/bag_*`, and
`val/patch_*` metrics for confusion matrices and localization audits.

## Available models

| Model | Registration name | Description |
|-------|------------------|-------------|
| MILInstance | `mil_instance` | Unified CNN + MLP + pooler |
| MILSInstanceMLP | `mils_instance_mlp` | Separated CNN (one per feature) |
| MILFeatExpert | `mil_feat_expert` | Per-feature experts + gating + abstract mixer |
| MILDSMIL | `mil_dsmil` | Critical-instance attention aggregator |
| MILTransMIL | `mil_transmil` | Transformer-based instance interaction |

## Available poolers

| Pooler | Registration name | Description |
|--------|------------------|-------------|
| Max | `max` | Maximum instance score |
| Mean | `mean` | Mean instance score |
| TopK | `topk` | Mean of top-k scores (fraction or fixed k) |
| Attention | `attention` | Learned attention-weighted pooling |
| LSE | `lse` | Log-sum-exp pooling |

## Output structure

Each training run produces:
```
{output_root}/{run_id}/seed_{seed}/
  config_resolved.yaml       # Exact config used
  checkpoints/best.ckpt      # Best model checkpoint
  train_metrics.log          # Plain-text epoch metrics and step progress
  train_progress.log         # Step-by-step progress with an ASCII bar
  logs/metrics.csv           # Lightning CSVLogger metrics
  logs/metrics_long.csv      # Long-format plain CSV metrics
  train_metrics_latest.json  # Latest training metrics
  val_metrics_latest.json    # Latest validation metrics
  test_metrics.json          # Final test metrics
  test_predictions.pt        # Raw test predictions
  *_confusion_matrices.json  # Bag/patch confusion matrices
  *_confusion_matrix.csv     # CSV format matrices
```
