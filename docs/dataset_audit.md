# Dataset Audit (`audit_preprocessed_dataset.py`)

## Why audit the dataset?

Before training a model to predict Zn-binding sites on protein surfaces, it's essential to understand the dataset's composition and potential biases. A model might learn to exploit spurious correlations — such as protein size or surface concavity — instead of genuine Zn-binding patterns.

This audit tool generates comprehensive per-protein metrics, statistical comparisons between positive and negative proteins, and visualisations to help you answer questions like:

- Are positive proteins systematically larger or more concave than negatives?
- What fraction of patches are labelled positive in Zn-binding proteins?
- Do feature distributions differ between positive and negative proteins?
- Are there outliers that could distort training?

## Quick start

```bash
python scripts/Analysis/audit_preprocessed_dataset.py \
  --preprocessed-root /path/to/preprocessed/root \
  --output-dir /path/to/audit_output \
  --positive-list data/Zn/positives.txt \
  --negative-list data/Zn/negatives.txt \
  --train-list data/Zn/train.txt \
  --val-list data/Zn/val.txt \
  --test-list data/Zn/test.txt
```

## Input format

The preprocessed root should contain one subdirectory per protein. Two formats are supported:

### Legacy format (modern_masif)

```
preprocessed_root/
  1ABC_A/
    precompute/
      _input_feat.npy
      _mask.npy
      _zn_labels.npy
      _list_indices.npy
      ...
```

### NNAF-style format

```
preprocessed_root/
  1ABC_A/
    features/
      feature_matrix.npy
      charge.npy
      ...
    patches/
      patch_indices.npy
      patch_mask.npy
      patch_labels.npz
    zinc/
      vertex_label_hard.npy
    surface/
      vertices.npy
      faces.npy
      normals.npy
    metadata.json
```

## Output files

| File | Description |
|---|---|
| `protein_metrics.csv` | One row per protein with all computed metrics |
| `group_summary.csv` | Statistical summaries grouped by label, split, and split+label |
| `bias_comparison.csv` | Positive vs negative comparison with SMD, Cohen's d, Cliff's delta |
| `strata_assignments.csv` | Strata assignment per protein (for stratified evaluation) |
| `audit_report.md` | Didactic report with embedded figures and interpretation |
| `figures/*.svg` | SVG figures for each metric family |
| `figures/correlation_heatmap_model_inputs.svg` | Pearson correlations between per-protein means of every model input channel |

The `correlation_heatmap_model_inputs.svg` figure is restricted to channels
present in the model input matrix. It includes the MaSIF base channels and any
available Lewis, CHED, AAindex, compactness, or other added channels. Labels,
protein size, global geometry, and evaluation-derived metrics are excluded.

## Key metrics explained

### Positive patch fraction

The **positive_patch_fraction** measures what fraction of a protein's surface patches are labelled as Zn-binding sites. For negative proteins, this value is 0 by definition. For positive proteins, a very low value (e.g., < 0.02) means the binding site is small relative to the whole protein surface, which can make detection harder.

### Concavity

Concavity measures how much the surface curves inward. Positive values indicate cavities/pockets. Zn typically binds in cavities, so some correlation between concavity and Zn presence is expected. However, if the concavity difference between positives and negatives is too large (SMD > 0.5), the model might just be learning to detect cavities rather than Zn-specific patterns.

### SMD (Standardised Mean Difference)

SMD quantifies the difference in means between two groups (positive vs negative) relative to their pooled standard deviation:

```
SMD = (mean_pos - mean_neg) / sqrt((std_pos² + std_neg²) / 2)
```

Interpretation:
- \|SMD\| < 0.1: ideal (no meaningful difference)
- 0.1 ≤ \|SMD\| < 0.2: acceptable
- 0.2 ≤ \|SMD\| < 0.5: warning (notable difference)
- \|SMD\| ≥ 0.5: problematic (large difference)

## CLI options

| Option | Description |
|---|---|
| `--preprocessed-root` | Root directory with per-protein subdirectories |
| `--output-dir` | Where to write audit outputs |
| `--positive-list` | Text file with positive protein IDs |
| `--negative-list` | Text file with negative protein IDs |
| `--train-list` | Text file with training protein IDs |
| `--val-list` | Text file with validation protein IDs |
| `--test-list` | Text file with test protein IDs |
| `--high-concavity-mode` | `fixed` (threshold) or `percentile` |
| `--high-concavity-threshold` | Fixed threshold for high concavity (default: 0.25) |
| `--high-concavity-percentile` | Percentile for high concavity (default: 90) |
| `--max-feature-values-per-protein` | Max feature values to sample per protein (default: 5000) |
| `--concavity-stratify-mode` | `quantile` or `fixed` for strata |
| `--skip-figures` | Skip SVG figure generation |
| `--quiet` | Reduce output verbosity |

## Using with stratified evaluation

The audit generates `strata_assignments.csv` which can be passed to evaluation:

```bash
python scripts/evaluate_checkpoint.py \
  --run_dir trained_models/experiment_x/run_1 \
  --strata-file audit_output/strata_assignments.csv
```

Or in experiment YAML configs:

```yaml
evaluation:
  strata_file: "audit_output/strata_assignments.csv"
  stratified_metrics: true
```
