# Stratified Evaluation

## Motivation

When evaluating a Zn-binding site prediction model, global metrics like AUROC or AUPRC can mask important performance variations across different types of proteins. A model might achieve good overall metrics by performing very well on "easy" cases (e.g., deep cavities) while failing on harder ones (e.g., flat surfaces with small binding sites).

Stratified evaluation breaks down performance metrics by protein characteristics — concavity, binding site extent, protein size — to reveal where the model succeeds and where it struggles.

## Key questions answered

- Does the model perform worse on flat positives (low concavity)?
- Does the model rely on concavity to detect Zn?
- Does recall drop when the binding site is very small?
- Does protein size affect the false positive rate?

## Workflow

### 1. Generate strata assignments

First, run the audit to generate `strata_assignments.csv`:

```bash
python scripts/Analysis/audit_preprocessed_dataset.py \
  --preprocessed-root /path/to/preprocessed/root \
  --output-dir audit_output \
  --positive-list data/Zn/positives.txt \
  --negative-list data/Zn/negatives.txt \
  --train-list data/Zn/train.txt \
  --val-list data/Zn/val.txt \
  --test-list data/Zn/test.txt
```

This produces `audit_output/strata_assignments.csv` with columns:

| Column | Description |
|---|---|
| `protein_id` | Protein identifier |
| `label` | positive / negative |
| `split` | train / val / test |
| `mean_concavity` | Mean concavity per vertex |
| `positive_patch_fraction` | Fraction of patches labelled positive |
| `n_vertices` | Number of surface vertices |
| `stratum_concavity` | flat_positive / medium_concavity_positive / high_concavity_positive / negative |
| `stratum_positive_extent` | small_site / medium_site / large_site / no_site |
| `stratum_size` | small_protein / medium_protein / large_protein |
| `stratum_combined` | Combined stratum (e.g., `flat_positive_small_site_medium_protein`) |

### 2. Evaluate with strata

Pass the strata file to the evaluation script:

```bash
python scripts/evaluate_checkpoint.py \
  --run_dir trained_models/experiment_x/run_1 \
  --data_root /path/to/preprocessed/root \
  --split val \
  --strata-file audit_output/strata_assignments.csv
```

This adds `stratified_metrics.csv`, `stratified_metrics.json`, and `stratified_report.md` to the evaluation output directory.

### 3. Use in experiment YAML configs

Add to your experiment YAML:

```yaml
evaluation:
  strata_file: "audit_output/strata_assignments.csv"
  stratified_metrics: true
  stratify_by:
    - concavity
    - positive_extent
    - size
```

After each training run, the post-train evaluation will automatically compute stratified metrics.

## Strata definitions

### Concavity strata (for positive proteins)

- **flat_positive**: Lowest tercile of mean concavity among positive proteins.
- **medium_concavity_positive**: Middle tercile.
- **high_concavity_positive**: Highest tercile.
- **negative**: All negative proteins.

### Positive extent strata

- **small_site**: Lowest tercile of `positive_patch_fraction`. The Zn-binding site covers a small fraction of the surface.
- **medium_site**: Middle tercile.
- **large_site**: Highest tercile. The binding site is large relative to the surface.
- **no_site**: Negative proteins (no Zn sites).

### Size strata

- **small_protein**: Lowest tercile of `n_vertices`.
- **medium_protein**: Middle tercile.
- **large_protein**: Highest tercile.

## Metrics computed per stratum

### Bag-level (protein-level)

- AUROC, AUPRC
- Accuracy, balanced accuracy, recall, precision, specificity, F1 (at threshold 0.5)
- n_proteins, n_positive, n_negative

### Patch-level

- AUROC, AUPRC
- Recall, precision, F1
- n_patches, n_positive_patches

### Positive-only ranking metrics

For strata containing positive proteins:

- **top1_hit_rate**: Fraction of positive proteins where the highest-scoring patch is positive.
- **top5_hit_rate**: Fraction where at least one of the top 5 patches is positive.
- **mean_score_gap**: Average gap between max score on positive patches and max score on negative patches.

## Interpreting results

### Concavity strata

If AUROC/AUPRC is much higher in `high_concavity_positive` than in `flat_positive`, the model may be relying on cavity geometry rather than Zn-specific patterns. Consider:

- Training with concavity-aware negative sampling
- Adding flat-surface positives to the training set
- Using stratified evaluation to monitor this gap

### Positive extent strata

If recall drops sharply for `small_site` proteins, the model struggles with small binding sites. This is expected to some degree — smaller sites are harder to detect — but a large gap suggests the model could benefit from:

- Hard negative mining focused on small-site proteins
- Adjusting the positive patch threshold during training
- Multi-scale patch strategies

### Size strata

If the false positive rate increases with protein size, the model is producing more false alarms on larger proteins (more patches → more chances for false positives). Mitigations:

- Size-aware pooling or normalisation
- Per-protein threshold calibration

## Output files

| File | Description |
|---|---|
| `stratified_metrics.csv` | Per-stratum metric rows |
| `stratified_metrics.json` | Same data in JSON format |
| `stratified_report.md` | Report with interpretation guidance |
