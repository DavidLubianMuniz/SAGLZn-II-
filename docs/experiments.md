# NNAF Experiment Suites

This document describes the NNAF experiment system for organized training runs.
It follows the same practical philosophy as the previous `modern_masif`
experiment runner: an experiment suite expands a YAML file into several training
jobs, runs each job across one or more seeds, and writes machine-readable
summaries that can be compared afterwards.

## Table of Contents

1. [Purpose](#purpose)
2. [Entry points](#entry-points)
3. [Directory structure](#directory-structure)
4. [YAML structure](#yaml-structure)
5. [Experiment types](#experiment-types)
6. [Data-source sweeps](#data-source-sweeps)
7. [Resource-aware parallel execution](#resource-aware-parallel-execution)
8. [Training metrics](#training-metrics)
9. [Confusion matrices](#confusion-matrices)
10. [Output files](#output-files)
11. [How to interpret results](#how-to-interpret-results)
12. [Practical workflow](#practical-workflow)

---

## Purpose

The experiment layer is responsible for comparing models, pooling strategies,
features, hyperparameters, and dataset sources without manually launching every
training run. A suite defines:

- the base training configuration;
- the set of values to vary;
- the random seeds to repeat;
- the GPU/subprocess execution policy;
- the output directory where per-seed and aggregate results are stored.

The experiment layer does not rebuild preprocessing outputs. It assumes that
the referenced `preprocessed_root`, `train_list`, `val_list`, and `test_list`
already exist.

---

## Entry points

Single training run:

```bash
python scripts/train/train.py --config configs/train/default.yaml
```

Single experiment suite:

```bash
python scripts/experiments/experiment.py --config configs/experiments/baselines/attention.yaml
```

Several suites queued sequentially:

```bash
python scripts/experiments/experiment.py --configs configs/experiments/sweeps/topk_sweep.yaml configs/experiments/ablations/feature_leave_one_out.yaml
```

Dry run, useful before launching expensive jobs:

```bash
python scripts/experiments/experiment.py --config configs/experiments/sweeps/data_source_sweep.yaml --dry-run
```

---

## Directory structure

Experiment YAMLs live under:

```text
configs/experiments/
  baselines/
  sweeps/
  ablations/
```

Experiment outputs are written under:

```text
outputs/experiments/
  suite_name/
    suite_metadata.json
    experiment_index.csv
    all_seed_results.csv
    config_level_summary.csv
    runs/
      config_id/
        config_metadata.json
        seed_summary.csv
        aggregate_summary.json
        seeds/
          seed_1/
            resolved_config.yaml
            run_config.json
            train.log
            status.json
            seed_result.json
            config_id_seed1/
              seed_1/
                metrics_final.json
                test_metrics.json
                train_confusion_matrices.json
                val_confusion_matrices.json
                test_confusion_matrices.json
                train_bag_confusion_matrix.csv
                train_patch_confusion_matrix.csv
                val_bag_confusion_matrix.csv
                val_patch_confusion_matrix.csv
                test_bag_confusion_matrix.csv
                test_patch_confusion_matrix.csv
                checkpoints/
```

The nested training directory is produced by the training script. The scheduler
also writes a compact `seed_result.json` in the scheduler seed directory so that
suite-level CSVs can be collected reliably.

---

## YAML structure

All suites share the same basic shape:

```yaml
experiment_name: topk_fraction_sweep
experiment_type: sweep
description: "Sweep top-k fraction from 0.01 to 0.10"

base_config: configs/train/default.yaml
seeds: [1, 2, 3]

sweep:
  mode: grid
  parameters:
    pooler.name: ["topk"]
    pooler.k_mode: ["fraction"]
    pooler.k: [0.01, 0.03, 0.05, 0.10]

execution:
  device: cuda
  gpus: [0]
  max_parallel_per_gpu: 1
  max_parallel_total: 1
  continue_on_error: true

output_root: outputs/experiments
```

Keys in `sweep.parameters` are applied to the resolved training YAML. For
example, `pooler.name` maps to `model.pooler.name` in the training config,
whereas `lr`, `batch_size`, `preprocessed_root`, or `patch_label` are applied
directly.

---

## Experiment types

Supported suite patterns are:

- `baseline`: one configuration, repeated for all seeds.
- `sweep`: one or more hyperparameters expanded as a grid.
- `pooler_comparison`: compare pooling modules such as attention, max, mean, or top-k.
- `model_comparison`: compare model families registered in `nnaf.models`.
- `ablation`: leave-one-feature-out, single-feature, or feature-group studies.
- `data_source_sweep`: compare different preprocessed dataset roots or split lists.

The implementation lives in `src/nnaf/experiments/config.py`; scheduling lives
in `src/nnaf/experiments/scheduler.py`.

---

## Data-source sweeps (Preprocessed Root Sweep)

Data-source sweeps answer the question: "does the same training setup behave
differently depending on the preprocessed data?" This is essential for comparing
different mesh resolutions, patch extraction strategies, or preprocessing
configurations.

**Experiment type:** `dataset_sweep` (also accepts `root_sweep` or
`preprocessed_root_sweep`).

### Why sweep over preprocessed roots?

You may have the same proteins preprocessed with different configurations:

- Different mesh resolutions (e.g., MSMS density 0.5, 1.0, 1.5)
- Different patch extraction parameters (nearest K vertices vs all vertices)
- Different feature computations
- Different labelling strategies

A preprocessed root sweep trains the same model on each root, letting you
compare which preprocessing works best for your task.

### YAML syntax

Three equivalent modes are supported. Choose the one that fits your style:

**Mode 1 — Explicit runs list (recommended, most readable):**

```yaml
experiment_type: dataset_sweep

dataset_sweep:
  runs:
    - run_id: "res_0_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_0_5"
        root_alias: "res_0_5"

    - run_id: "res_1_0"
      set:
        root_dir: "outputs/preprocess/zinc_res_1_0"
        root_alias: "res_1_0"

    - run_id: "res_1_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_1_5"
        root_alias: "res_1_5"
```

**Mode 2 — Compact alias+path list:**

```yaml
dataset_sweep:
  parameter: "root_dir"
  alias_key: "root_alias"
  values:
    - alias: "res_0_5"
      path: "outputs/preprocess/zinc_res_0_5"
    - alias: "res_1_0"
      path: "outputs/preprocess/zinc_res_1_0"
```

**Mode 3 — Generic dict (any key becomes a config override):**

```yaml
dataset_sweep:
  values:
    - root_dir: "outputs/preprocess/zinc_res_0_5"
      root_alias: "res_0_5"
    - root_dir: "outputs/preprocess/zinc_res_1_0"
      root_alias: "res_1_0"
```

### Per-root train/val/test lists

By default, all roots share the same protein ID lists defined in `base_config`.
If a root has different available proteins (e.g., some preprocessing jobs
failed), you can specify per-root lists:

```yaml
dataset_sweep:
  runs:
    - run_id: "res_0_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_0_5"
        root_alias: "res_0_5"
        train_dataset: "outputs/preprocess/zinc_res_0_5/lists/train.txt"
        validation_dataset: "outputs/preprocess/zinc_res_0_5/lists/val.txt"
```

Per-root lists override the global ones.

### Run IDs and naming

When `root_alias` is set, run directories use the alias instead of
auto-generated config IDs:

```
outputs/experiments/preprocessed_root_sweep/runs/res_0_5/seeds/seed_1/
outputs/experiments/preprocessed_root_sweep/runs/res_0_5/seeds/seed_2/
outputs/experiments/preprocessed_root_sweep/runs/res_1_0/seeds/seed_1/
...
```

### Root validation

Before any training starts, the experiment runner validates every
preprocessed root:

- Root directory exists
- Required protein IDs are present in the root
- Feature files are available
- Labels exist (if required)
- Patch index files exist (if vertex pooling is enabled)
- Feature compatibility with `data.features`

Validation errors stop the entire suite early — you won't waste time training
on incomplete data. Warnings are logged but don't stop execution.

A `root_validation_summary.csv` is written to the suite directory.

### Vertex pooling uses the correct root

This is critical. When vertex pooling is enabled, it reads `patch_indices`,
`patch_mask`, `patch_distances`, and surface PLY files **from the same
preprocessed root used for training**. The system records
`vertex_pooling_source_root` in evaluation metadata to guarantee traceability.

If the root used for evaluation doesn't match the training root, an error is
raised.

### Recomputing vertex pooling without retraining

If you have saved patch predictions and want to recompute vertex-level
predictions (e.g., with different pooling strategies), use
`evaluate_checkpoint.py`:

```bash
# Single run:
python scripts/evaluate_checkpoint.py --run_dir outputs/experiments/mesh_sweep/res_1_0/seed_1 --data_root outputs/preprocess/zinc_res_1_0 --vertex_pooling --vertex_pooling_strategies central,mean,max

# Process entire suite (all configs, best seed each):
python scripts/evaluate_checkpoint.py --process-suite outputs/experiments/mesh_sweep --data_root outputs/preprocess/zinc_res_1_0 --dataset val --vertex_pooling --export_plys
```

### Generating PLYs from the best seed of each config

If the experiment was trained or evaluated without PLY export, use
`scripts/generate_plys.py`. It scans the suite, reads
`aggregated/best_seed.json` for each config, loads that seed checkpoint, and
writes PLYs for the requested split.

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0
```

If paths in `config.json` point to another machine, pass explicit overrides:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --root-dir /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000 --val-dataset /home/davidi.lubian/modern_masif/data/datasets/Zn/val.txt --normalization-stats-path /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000/normalization_stats.json --dataset val --gpu 0
```

Use `--force` when vertex-pooling metrics already exist but the PLY files were
not exported. Use `--configs cfg_000 cfg_003` to export only selected configs.
PLYs are written to
`runs/<cfg>/ply_exports/vertex_pooling/per_protein_vertex_ply/`.

This script is compatible with the Zn v2 feature channels. It reads the
selected feature list from `hparams.json` and the actual channel names from
`precompute/_input_feat_names.npy`, so PLY fields such as
`feat_zn_lewis_strict`, `feat_ched_constellation_score`, and
`feat_aaidx_CHAM820101_polarizability` are preserved when present in
`_input_feat.npy`.

### Comparing results across roots

The experiment summary (`experiment_index.csv`, `seed_summary.csv`) includes
`root_alias` and `preprocessed_root` columns. Aggregate by root to compare:

- Bag AUROC/AUPRC per root
- Patch AUROC/AUPRC per root
- Vertex AUROC/AUPRC per root (if vertex pooling enabled)
- Training time per root (cost vs. accuracy trade-off)

### Computational cost tracking

Each run records:
- `train_duration_seconds`: total training wall time
- `n_vertices_mean`, `n_patches_mean`: average protein size in this root
- `mean_patch_size`: average patch vertices

Use these to decide whether a finer mesh resolution justifies its extra
computational cost.

### Example YAML

See `scripts/Train/experiments/preprocessed_root_sweep.yaml` for a complete,
working example.

---

## Resource-aware parallel execution

The experiment scheduler can run several training subprocesses on the same GPU.
The manual limit is controlled by:

```yaml
execution:
  gpus: [0, 1]
  max_parallel_per_gpu: 20
  max_parallel_total: 40
```

This means: "I have two GPUs and I am willing to run up to 20 trainings on each
GPU." By itself, this is only a slot limit. It does not know whether 20 runs fit
in VRAM. To make the scheduler safer, enable resource-aware admission:

```yaml
execution:
  resource_aware:
    enabled: true
    use_nvidia_smi: true
    memory_margin_fraction: 0.10
    min_free_memory_mib: 1024
    estimator:
      sample_proteins: 32
      patches_per_protein_percentile: 95
      base_process_mib: 1200
      dataloader_worker_mib: 120
      activation_safety_factor: 1.35
    compute:
      enabled: true
      max_compute_fraction_per_gpu: 0.95
```

When enabled, each model class can expose `estimate_training_resources(...)`.
For the current MIL models this estimate uses:

- model hyperparameters such as `emb_dim`, number of rotations, convolution
  layers, separated/unified branches, and pooler type;
- training hyperparameters such as `batch_size` and `num_workers`;
- sampled preprocessing outputs, especially `patch_indices.npy`, to estimate
  patches per protein and vertices per patch.

The scheduler queries `nvidia-smi` when available, reserves a safety margin, and
launches only runs whose estimated memory fits. For example, if you request 20
runs per GPU but the estimate says each run needs about 1 GiB and the usable
free memory is 10 GiB, the scheduler will launch roughly 9 runs after leaving
the configured margin. The exact number also depends on the compute guard and
the current free memory reported at scheduler start.

Important limitations:

- VRAM is estimated, not measured. CUDA kernels, allocator fragmentation, and
  PyTorch internals can still move the true peak.
- The compute guard is a heuristic. It prevents extreme oversubscription, but
  GPU utilization depends on the actual hardware and data pipeline.
- If a run is close to the limit, reduce `batch_size`, reduce concurrency, or
  increase `memory_margin_fraction` / `min_free_memory_mib`.

The scheduler writes `resource_plan.json` in the suite directory. It contains
GPU memory information, per-configuration estimates, and reserve/release
decisions, which is useful for debugging OOM-related behavior.

### GPU index mapping

GPUs in the YAML are **logical** indices. On a cluster where Slurm sets
`CUDA_VISIBLE_DEVICES=2,3`, logical GPU 0 maps to physical GPU 2 and logical
GPU 1 maps to physical GPU 3. The scheduler detects this from the environment
and:

- queries `nvidia-smi` for the **physical** GPUs that belong to you;
- launches each subprocess with `CUDA_VISIBLE_DEVICES=<physical_id>`, so the
  training script sees exactly one GPU and uses `cuda:0`.

If `CUDA_VISIBLE_DEVICES` is not set (local workstation), logical and physical
indices are the same. The scheduler prints the mapping on startup:

```
[Scheduler] GPU mapping (inherited CUDA_VISIBLE_DEVICES=2,3):
            logical=0→physical=2 (126000MiB usable),
            logical=1→physical=3 (128000MiB usable)
```

Setting `gpus: [0]` in the YAML always means "the first GPU assigned to me".

### Oversized single runs

A training run whose estimated VRAM exceeds the usable capacity of every GPU
is rejected with `[resource-fail]` to avoid guaranteed OOM. If the estimate is
known to be conservative for your model or dataset, set:

```yaml
execution:
  resource_aware:
    allow_oversized_single_run: true
```

This skips the oversized check and allows the run through. Actual VRAM usage
will still be limited by the GPU, so an OOM during training is still possible.

---

## Training metrics

Training optimizes only the protein/bag label. Reports can still include two
metric levels:

- **Bag level**: one prediction per protein. The target comes from the
  protein-level `binary_label` in the list or preprocessing metadata.
- **Patch level**: one prediction per patch, reported only for validation/test
  localization analysis. Patch targets can be hard or soft, depending on
  `patch_label`; confusion metrics binarize them with `classification_threshold`.

The default threshold is defined in `configs/train/default.yaml`:

```yaml
classification_threshold: 0.5
```

For the training stage, only bag-level metrics are computed. For validation and
test, the system also computes patch-level metrics when patch labels are
available:

- AUROC and AUPRC when both classes are present;
- true negatives, false positives, false negatives, true positives;
- accuracy and balanced accuracy;
- precision, recall/sensitivity, specificity, negative predictive value;
- F1 score, Matthews correlation coefficient, false-positive rate, and false-negative rate.

---

## Confusion matrices

The confusion matrix layout is:

```text
                 predicted negative   predicted positive
true negative            TN                    FP
true positive            FN                    TP
```

The same layout is used for bag-level and patch-level files:

- `train_bag_confusion_matrix.csv`
- `train_patch_confusion_matrix.csv`
- `val_bag_confusion_matrix.csv`
- `val_patch_confusion_matrix.csv`
- `test_bag_confusion_matrix.csv`
- `test_patch_confusion_matrix.csv`

The JSON files include both matrices and derived metrics:

- `train_confusion_matrices.json`
- `val_confusion_matrices.json`
- `test_confusion_matrices.json`

Patch-level metrics can involve many more examples than bag-level metrics,
because every protein contributes many patches. They should therefore not be
interpreted as equivalent evidence. Bag-level metrics measure protein
classification, while patch-level metrics measure localization/instance quality.

---

## Output files

Important per-seed files:

- `resolved_config.yaml`: exact training config after suite overrides.
- `train.log`: stdout/stderr of the training subprocess.
- `status.json`: scheduler status, exit code, duration, and metric path.
- `seed_result.json`: compact metrics used by suite aggregation.
- `metrics_final.json`: full final metrics produced by the training script.
- `test_metrics.json`: test-stage metrics.
- `test_predictions.pt`: raw test predictions and patch scores.
- `*_confusion_matrices.json`: bag and patch matrices with derived metrics.
- `*_bag_confusion_matrix.csv`: bag confusion matrix.
- `*_patch_confusion_matrix.csv`: patch confusion matrix.

Important suite-level files:

- `all_seed_results.csv`: one row per config and seed.
- `seed_summary.csv`: per-config seed metrics.
- `aggregate_summary.json`: mean/std summary for one config.
- `config_level_summary.csv`: comparison across experiment configs.
- `experiment_index.csv`: compact config index for viewers and scripts.

---

## How to interpret results

Use bag-level metrics for the main biological question: whether a protein is
predicted as Zn-binding. Use patch-level metrics for localization quality: where
on the surface the model places evidence.

Recommended checks:

1. Inspect `val_auroc`, `val_accuracy`, `val_recall`, `val_precision`, `val_f1`, and `val_kappa`. The explicit NNAF aliases `val/bag_*` are still written for reports and confusion matrices.
2. Inspect `test/bag_*` only after selecting the model.
3. Compare `bag_recall` and `bag_specificity`; a model can look accurate while
   missing positives or overcalling negatives.
4. Inspect patch-level `precision`, `recall`, and `f1` to understand whether
   localization is too broad or too conservative.
5. Use data-source sweeps to test whether performance depends on a particular
   preprocessing root, split file, or dataset construction strategy.

---

## Practical workflow

1. Build or choose dataset lists with `scripts/dataset/build_zinc_dataset.py`.
2. Run preprocessing on `train.txt`, `val.txt`, and `test.txt`.
3. Run a baseline attention experiment.
4. Run a data-source sweep if several dataset versions exist.
5. Run architecture, pooler, and feature ablations.
6. Select models using validation metrics.
7. Report held-out test metrics, including bag-level and patch-level confusion matrices.
