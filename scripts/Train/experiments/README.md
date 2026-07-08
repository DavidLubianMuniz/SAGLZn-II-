# Experiment Suites

`experiment.py` is the central entry point for all organized training runs. It reads
a YAML config, builds a suite of jobs (one per hyperparameter combination × seed),
and runs them with optional parallelism, checkpointing, and evaluation.

## Directory Structure

Experiments are organized by category:

```
scripts/Train/experiments/
├── README.md
├── pooling/                     # Pooler comparisons and sweeps
│   ├── pooler_comparison.yaml
│   ├── topk_sweep.yaml
│   ├── topk_ratio_sweep.yaml
│   └── small_topk_ratio_sweep.yaml
├── attention_regularized/       # Attention entropy, diversity, multi-head
│   ├── attention_entropy_mode_sweep.yaml
│   ├── attention_entropy_reg_sweep.yaml
│   └── attention_multihead_diversity.yaml
├── abstract_features/           # AbstractFeatureMixer experiments
│   ├── abstract_mixer_sweep.yaml
│   ├── abstract_mixer_entropy_sweep.yaml
│   ├── abstract_mixer_diversity_grid.yaml
│   ├── abstract_mixer_gate_l1_sweep.yaml
│   ├── abstract_mixer_n_features_grid.yaml
│   ├── abstract_mixer_norm_sweep.yaml
│   ├── abstract_mixer_temperature_sweep.yaml
│   └── abstract_pairwise.yaml
├── architectures/               # Model architecture comparisons + DSMIL/TransMIL
│   ├── model_sweep.yaml
│   ├── dropout_sweep.yaml
│   ├── normalization_sweep.yaml
│   ├── dsmil_baseline.yaml
│   ├── dsmil_sweep.yaml
│   ├── transmil_baseline.yaml
│   ├── transmil_sweep.yaml
│   └── mil_architecture_comparison.yaml
├── losses/                      # Auxiliary loss experiments
│   └── bag_ranking_loss_sweep.yaml
├── combined/                    # Combined technique experiments
│   └── topk_abstract_combined.yaml
├── ablations/                   # Feature ablation studies
│   ├── feature_ablations_leave_one_out.yaml
│   └── feature_ablations_single.yaml
└── data/                        # Data processing experiments
    ├── patch_vertex_cap_sweep.yaml
    └── patch_vertex_cap_high_sweep.yaml
```

```bash
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml --dry-run
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml --resume
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml --stop
```

---

## CLI Reference

| Flag | Description |
|---|---|
| `--config PATH` | YAML / JSON / TOML / `.py` experiment config |
| `--dry-run` | Print the plan without training |
| `--resume` | Skip only seeds whose training, checkpoint, evaluation, and requested vertex-pooling/PLY outputs are complete |
| `--force-eval` | Re-run evaluation even if the seed is already complete |
| `--force-retrain` | Retrain even if a checkpoint already exists |
| `--gpus 0,1` | Override the GPU list from the config |
| `--stop` | Send SIGTERM to the running suite process group (reads the pidfile) |
| `--stop-timeout N` | Seconds to wait after SIGTERM (default 30) |
| `--force-stop` | Escalate to SIGKILL if the suite or its children ignore SIGTERM |
| `--pid-file PATH` | Override the default pidfile location |
| `--list-examples` | Print available built-in example configs |
| `--example NAME` | Run a built-in example config by name |
| `--print-example NAME` | Print a built-in example config as JSON |

### Watchdog / Stall Detection

| Flag | Default | Description |
|---|---|---|
| `--enable-watchdog` | `false` | Enable heartbeat-based stall detection for parallel runs |
| `--stall-timeout-seconds` | `1800` | Seconds without heartbeat before marking stalled |
| `--heartbeat-interval-seconds` | `60` | How often each run writes a heartbeat |

### Safe Concurrency Mode

| Flag | Default | Description |
|---|---|---|
| `--high-concurrency-safe-mode` | `false` | Set DataLoader workers to 0, disable persistent workers/prefetch, set torch threads=1 |
| `--torch-num-threads-per-process` | `null` | Override `torch.set_num_threads()` per training run |
| `--torch-num-interop-threads-per-process` | `1` | Configure PyTorch inter-op threads once when each worker process starts |

---

## Running Many Jobs Per GPU Safely

Parallel suites use one spawned **process** per simultaneous training run.
`jobs_per_gpu` controls how many independent processes are assigned to each
GPU. The versioned suites default to `1`; higher values remain supported but
must fit GPU memory and the CPU allocation granted by the scheduler.

### Known issues at high concurrency

- **Silent stalls**: processes stop progressing without errors. Typical causes
  are filesystem I/O saturation or GPU memory pressure.
- **DataLoader deadlocks**: `persistent_workers=True` + high `num_workers` +
  many parallel runs can exhaust system resources.
- **CPU oversubscription**: 18 runs × 4 torch threads = 72 threads competing
  for CPU cores.

### Recommended safe configuration

```bash
python scripts/Train/experiment.py \
  --config <config> \
  --gpus 0,1 \
  --high-concurrency-safe-mode \
  --enable-watchdog \
  --resume
```

**Safe mode** sets per run:
- `num_workers = 0`
- `persistent_workers = False`
- `prefetch_factor = None`
- `torch.set_num_threads(1)`
- `torch.set_num_interop_threads(1)` once per worker process

### Gradual scaling guide

1. Start with `jobs_per_gpu: 1`.
2. Increase to `2` only after checking GPU memory and scheduler CPU usage.
3. Higher values are supported; keep `num_workers: 0` and budget native threads
   as `GPUs × jobs_per_gpu × torch threads per process`.
4. Use `--enable-watchdog` whenever `jobs_per_gpu > 1`.

### Handling stalled runs

With watchdog enabled:
1. Each run writes a `heartbeat.json` every epoch (and every 50 batches).
2. The parent thread monitors heartbeats every 2 minutes.
3. If a run has no heartbeat for `STALL_TIMEOUT_SECONDS` (default 30 min), it is marked
   `failed_stalled` and the suite continues with other runs.
4. On `--resume`, stalled or failed runs are retried. If `last.ckpt` exists and training did not finish, Lightning resumes from it. If training finished but evaluation/PLY export failed, the checkpoint is reused and only the final evaluation is repaired.

```bash
# Relaunch: skips completed runs and repairs failed/incomplete runs
python scripts/Train/experiment.py --config <config> --resume
```

---

## YAML Structure

Every config shares the same top-level skeleton:

```yaml
experiment_name: my_experiment        # output directory name
experiment_type: sweep                # see Experiment Types below

base_config:                          # default hyperparameters for all jobs
  model: mil_instance
  pooler: topk
  # ... full list in Base Config Reference

seeds: [1, 2, 3]                      # list of random seeds; each job runs once per seed

# type-specific section (sweep / grid / sweeps / etc.)
sweep:
  variable: topk_ratio
  values: [0.01, 0.05, 0.10]

evaluation:                           # post-training evaluation options
  evaluate_after_train: true
  export_plys: false
  vertex_pooling:
    enabled: true
    strategies: [mean, max, median, noisy_or, logit_mean]

parallel:                             # parallel execution (see Parallel Execution)
  enabled: false
  gpus: [0, 1]
  jobs_per_gpu: 1

dataset_cache:                        # dataset caching (see Dataset Cache)
  mode: none

output_root: /path/to/output          # optional; default: ~/trained_models/experiment_suites
```

---

## Experiment Types

### `single`

Trains one configuration (the `base_config`) with all seeds. No sweep.

```yaml
experiment_name: single_run
experiment_type: single

base_config:
  model: mil_instance
  pooler: topk
  pooler_mode: direct
  topk_mode: ratio
  topk_ratio: 0.05
  rho: 4
  theta: 4
  emb_dim: 64
  n_rotations: 4
  lr: 0.0003
  weight_decay: 0.001
  max_epochs: 100
  patience: 5
  features: masif_base
  root_dir: /data/precompute
  train_dataset: /data/datasets/train.txt
  validation_dataset: /data/datasets/val.txt

seeds: [1, 2, 3]
```

---

### `sweep`

Varies one hyperparameter across a list of values. Each value becomes a separate
config, and each config is trained for all seeds.

```yaml
experiment_type: sweep

sweep:
  variable: topk_ratio            # any base_config key
  values: [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
```

Total jobs = `len(values) × len(seeds)`.

---

### `sequential_sweeps`

Defines multiple sweeps in a single config so they all run without manual
intervention. Each sweep varies one variable with its own value list; all sweeps
use the same `base_config`. Jobs are ordered sweep by sweep: all jobs of the first
sweep finish before the second sweep starts (in serial mode), or they are all
submitted at once up to the `jobs_per_gpu` limit (in parallel mode).

```yaml
experiment_name: hparam_search
experiment_type: sequential_sweeps

base_config:
  model: mil_instance
  pooler: topk
  pooler_mode: direct
  topk_mode: ratio
  topk_ratio: 0.05      # default while sweeping other params
  rho: 4
  lr: 0.0003
  weight_decay: 0.001
  max_epochs: 100
  patience: 5
  features: masif_base
  root_dir: /data/precompute
  train_dataset: /data/datasets/train.txt
  validation_dataset: /data/datasets/val.txt

seeds: [1, 2, 3]

sweeps:
  - variable: topk_ratio
    values: [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
  - variable: rho
    values: [2, 4, 6, 8]
  - variable: lr
    values: [0.0001, 0.0003, 0.001, 0.003]
  - variable: emb_dim
    values: [32, 64, 128]
  - variable: weight_decay
    values: [0.0001, 0.001, 0.01]
```

Total jobs = `sum(len(sweep.values) for sweep in sweeps) × len(seeds)`.

> **Note:** each sweep uses the same fixed `base_config`. The sweeps are not
> adaptive — the best value found in sweep 1 is not automatically used as the
> base for sweep 2. Analyze `analysis_ready/all_seed_results.csv` after the run
> to find the best value per variable.

---

### `grid`

Cartesian product of two or more parameters. Use when you want to study the
interaction between hyperparameters.

```yaml
experiment_type: grid

grid:
  topk_ratio: [0.01, 0.05, 0.10]
  rho: [4, 6, 8]
  lr: [0.0001, 0.0003]
```

Total jobs = product of all list lengths × `len(seeds)`.
The above example generates 3 × 3 × 2 = 18 configs × 3 seeds = 54 runs.

> Use `sweep` or `sequential_sweeps` when you assume parameters are independent;
> use `grid` when you suspect they interact.

---

### `ablation`

Studies the effect of changing the input feature set. Common modes:

**Leave-one-out** — trains once with all features and once with each feature
removed, to measure the contribution of each:

```yaml
experiment_type: ablation

ablations:
  mode: leave_one_out
  group: masif_base         # feature group to ablate (default: masif_base)
  include_all: true         # also train the full-feature baseline (default: true)
```

**Single-feature** — trains with only one feature at a time:

```yaml
experiment_type: ablation

ablations:
  mode: single
  features: [shape_index, ddc, hbond, charge, hphob]
```

**Add-one** — trains the base group plus one extra feature at a time. This is
the recommended mode for checking Zn v2 channels without mixing everything at
once:

```yaml
experiment_type: ablation

ablations:
  mode: add_one
  group: masif_base
  features: [zn_lewis_strict, ched_constellation_score, ched_ca_compactness]
```

**Custom feature sets:**

```yaml
experiment_type: ablation

ablations:
  mode: custom
  sets:
    - name: morph_only
      features: {mode: only, features: [shape_index, ddc]}
    - name: chem_only
      features: {mode: only, features: [hbond, charge, hphob]}
    - name: base_plus_lewis_strict
      features: {mode: all, group: masif_base, include: [zn_lewis_strict]}
    - name: only_ched_constellation
      features: {mode: only, features: [ched_constellation_score]}
```

Ready-to-edit Zn v2 example: `scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml`.

---

### `pooler_comparison`

Trains the same data with different pooler configurations side by side.

```yaml
experiment_type: pooler_comparison

pooler_comparison:
  poolers:
    - {name: attention,        pooler: attention, pooler_mode: attention}
    - {name: max,              pooler: max,       pooler_mode: direct}
    - {name: gmean,            pooler: gmean,     pooler_mode: direct}
    - {name: lse,              pooler: lse,       pooler_mode: direct}
    - {name: topk_fixed_10,    pooler: topk,      pooler_mode: direct, topk_mode: fixed,  topk_k: 10}
    - {name: topk_ratio_5pct,  pooler: topk,      pooler_mode: direct, topk_mode: ratio,  topk_ratio: 0.05}
```

---

### `model_comparison`

Trains the same data with different model architectures.

```yaml
experiment_type: model_comparison

model_comparison:
  models:
    - mil_instance
    - mils_instance_mlp
    - mils_hybrid_mlp
    - feature_expert
```

---

## Models

All models are MIL (Multiple Instance Learning) classifiers that take a bag of
surface patches as input and predict a bag-level binding probability.

### `mil_instance`

Standard MIL instance model. Each patch is embedded by a CNN and the embeddings
are aggregated by the pooler. Recommended default.

```yaml
model: mil_instance
emb_dim: 64          # patch embedding dimension
rho: 4               # radial bins in the polar coordinate grid
theta: 4             # angular bins
n_rotations: 4       # rotational data augmentations
n_cnn_mlp_layers: 3  # depth of the CNN MLP head
```

### `mils_instance_mlp`

Variant of `mil_instance` with an MLP head instead of the default FC layers.

```yaml
model: mils_instance_mlp
emb_dim: 64
```

### `mils_hybrid_mlp`

Hybrid model that combines patch embeddings with global bag features via a
learned fusion layer.

```yaml
model: mils_hybrid_mlp
emb_dim: 64
```

### `feature_expert`

Gated mixture-of-experts model where each expert specialises in a subset of
input features. Highest capacity; needs more data to generalise.

```yaml
model: feature_expert
emb_dim: 64
```

`feature_expert` can optionally learn abstract feature mixtures before the CNN.
The mixer learns K rows `A[k, f]` over the original feature axis and can either
replace the original features or concatenate the learned abstractions.

```yaml
model: feature_expert
use_abstract_mixer: true
n_abstract_features: 4
abstract_mixer_mode: concat      # concat | replace
abstract_mixer_norm: softmax     # softmax | entmax15 | sparsemax
abstract_mixer_use_gates: true
abstract_mixer_entropy_reg: 0.001
abstract_mixer_diversity_reg: 0.001
abstract_mixer_diversity_tau: 0.6
```

Use `replace` to force the rest of the model to use only the learned K abstract
features. Use `concat` to keep the original F features and append the K learned
ones. `entmax15` and `sparsemax` use the optional `entmax` package when it is
installed; otherwise the code warns and falls back to softmax.

#### Recommended abstract-mixer experiments

The repository includes ready-to-run configs for the mixer parameters. Start
with the feature-count grid, then tune regularisation only around the best mode
and K.

| Config | Type | Purpose |
|---|---|---|
| `abstract_mixer_n_features_grid.yaml` | grid | Main experiment: compare `replace` vs `concat` across K = 1, 2, 3, 4, 5, 6, 8 |
| `abstract_mixer_norm_sweep.yaml` | sweep | Compare `softmax`, `entmax15`, and `sparsemax` row normalisation |
| `abstract_mixer_entropy_sweep.yaml` | sweep | Tune sparsity pressure on each abstract feature row |
| `abstract_mixer_diversity_grid.yaml` | grid | Tune the related pair `abstract_mixer_diversity_reg` and `abstract_mixer_diversity_tau` |
| `abstract_mixer_gate_l1_sweep.yaml` | sweep | Tune how strongly complete abstract features can be switched off |
| `abstract_mixer_temperature_sweep.yaml` | sweep | Tune the sharpness of the row-normalisation distribution |

Example:

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/abstract_features/abstract_mixer_n_features_grid.yaml \
  --dry-run
```

Built-in examples are also registered:

```bash
python scripts/Train/experiment.py --example abstract_mixer_n_features_grid --dry-run
python scripts/Train/experiment.py --example abstract_mixer_diversity_grid --dry-run
```

Note: `entmax15` and `sparsemax` require the optional `entmax` package. Without
it, they fall back to `softmax`, so the norm sweep is only scientifically useful
when that dependency is installed.

When the mixer is enabled, training/evaluation writes
`abstract_features_summary.json` and `abstract_features_weights.csv`. These are
indexed by Results Analyzer together with the standard seed/config summaries.

---

### Attention Regularization Experiments

Test attention entropy modes, multi-head diversity, and their interaction.

| Config | Type | Purpose |
|---|---|---|
| `attention_entropy_mode_sweep.yaml` | sweep | Compare `minimize`, `maximize`, and `target` entropy modes |
| `attention_entropy_reg_sweep.yaml` | sweep | Sweep `lambda_attention_entropy` from 0 to 0.1 in minimize mode |
| `attention_multihead_diversity.yaml` | grid | Compare 1/2/4 heads × diversity reg (0, 1e-3, 1e-2) |

**Hypothesis:** Minimizing attention entropy forces the model to concentrate on fewer patches.
This should improve patch-level metrics when the true binding signal is sparse.
Maximizing entropy serves as a control. Multi-head diversity prevents head collapse.

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/attention_regularized/attention_entropy_mode_sweep.yaml
```

---

### Pairwise Features Experiment

Tests whether pairwise feature products help the abstract mixer.

| Config | Type | Purpose |
|---|---|---|
| `abstract_pairwise.yaml` | grid | Pairwise (on/off) × K abstract features (2-5) |

**Hypothesis:** With F=5, a linear abstract mixer cannot capture interactions
like `curvature × electrostatics`. Adding 10 pairwise terms before the mixer
provides these interaction terms, potentially improving the learned abstractions.

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/abstract_features/abstract_pairwise.yaml
```

---

### Ranking Loss Experiment

Tests bag-level pairwise ranking loss as an auxiliary objective.

| Config | Type | Purpose |
|---|---|---|
| `bag_ranking_loss_sweep.yaml` | sweep | Sweep `bag_ranking_weight` from 0 to 0.5 |

**Hypothesis:** Directly optimizing the ranking (positive bags score higher than
negative bags) improves AUROC beyond what BCE alone achieves, especially in
imbalanced settings.

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/losses/bag_ranking_loss_sweep.yaml
```

---

### Combined Experiments

| Config | Type | Purpose |
|---|---|---|
| `topk_abstract_combined.yaml` | sweep | Top-k ratio sweep with abstract mixer enabled |

---

## DSMIL-like (`model: dsmil`)

DSMIL-like is a critical-instance attention MIL model. It selects the instance
with the highest score as the "critical instance" and builds a bag representation
by comparing every instance to that anchor via learnable Q/K/V projections.

**Difference from top-k pooling:**
- Top-k poolers aggregate instance **scores** directly (score → bag score).
- DSMIL uses scores to **select an anchor**, then aggregates instance
  **embeddings** weighted by similarity to the anchor (embedding → bag score).

**Hypothesis:** Using the most positive patch as context to weigh all patches
produces a richer bag representation than independent pooling of scores.

**When it might help:**
- When the binding signal is concentrated in one region but the context
  (surrounding patches) matters.
- When simple pooling loses structural information from embeddings.

**Risks:**
- If the critical instance selection is noisy, the whole bag representation
  degrades.
- Less interpretable than top-k (attention weights depend on similarity, not
  raw scores).

**Key hyperparameters:**

| Key | Default | Description |
|---|---|---|
| `dsmil_hidden_dim` | `128` | Hidden dim of Q/K/V projections |
| `dsmil_projection_dim` | `null` | Q/K projection dim (null = hidden_dim) |
| `dsmil_similarity` | `dot` | Similarity: `dot` (scaled dot-product) or `cosine` |
| `dsmil_dropout` | `0.0` | Dropout in bag classifier |

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/architectures/dsmil_baseline.yaml
```

---

## TransMIL-lite (`model: transmil`)

TransMIL-lite applies a lightweight Transformer encoder over instance embeddings,
allowing patches to interact via self-attention before the bag prediction.

**Architecture:**
1. Instance embeddings from CNN backbone.
2. Linear projection to Transformer hidden dim.
3. Optional learnable CLS token prepended.
4. 1-2 TransformerEncoder layers (self-attention + FFN).
5. Pooling: CLS token, mean, max, or top-k.
6. Bag classifier MLP.

**When it might help:**
- When patch-patch interactions matter (e.g., cooperative binding).
- When the binding site spans multiple interacting patches.

**Risks:**
- O(N²) memory from self-attention. Use `transmil_max_instances` to cap.
- More parameters → risk of overfitting on small MIL datasets.
- Slower training than simple poolers.

**Memory control:**
Set `transmil_max_instances` to limit instances per bag. During training,
instances are randomly subsampled. During evaluation, the first N are kept.

**Key hyperparameters:**

| Key | Default | Description |
|---|---|---|
| `transmil_hidden_dim` | `128` | Transformer hidden dim |
| `transmil_num_layers` | `1` | Number of Transformer encoder layers |
| `transmil_num_heads` | `2` | Attention heads (hidden_dim must be divisible) |
| `transmil_ff_dim` | `null` | Feed-forward dim (null = 4 × hidden_dim) |
| `transmil_dropout` | `0.0` | Dropout in Transformer and classifier |
| `transmil_activation` | `relu` | `relu` or `gelu` |
| `transmil_use_cls_token` | `true` | Prepend learnable CLS token |
| `transmil_pooling` | `cls` | `cls`, `mean`, `max`, or `topk` |
| `transmil_topk_k` | `null` | K for topk pooling mode |
| `transmil_max_instances` | `null` | Cap instances per bag (null = no cap) |

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/architectures/transmil_baseline.yaml
```

---

## Architecture Comparison

| Config | Type | Purpose |
|---|---|---|
| `dsmil_baseline.yaml` | single | DSMIL with default params (dot, 128) |
| `dsmil_sweep.yaml` | grid | Similarity × hidden_dim sweep |
| `transmil_baseline.yaml` | single | TransMIL-lite default (1 layer, 2 heads, CLS) |
| `transmil_sweep.yaml` | grid | Layers × heads × pooling sweep |
| `mil_architecture_comparison.yaml` | comparison | Compare dsmil, transmil, mil_instance, feature_expert |

**Recommended order for architecture comparison:**
1. `pooling/pooler_comparison.yaml` — baseline poolings (max, topk, attention).
2. `architectures/dsmil_baseline.yaml` — critical-instance attention.
3. `architectures/transmil_baseline.yaml` — self-attention Transformer.
4. `architectures/mil_architecture_comparison.yaml` — side-by-side comparison.
5. Combine with abstract features if beneficial.

**Metrics to watch:**
- `bag_auroc`, `bag_auprc`, `bag_bce` — bag-level quality.
- `patch_auroc`, `patch_auprc`, `patch_f1_05` — patch-level interpretability.
- Training time and GPU memory — TransMIL is significantly heavier.
- Stability across seeds — DSMIL/TransMIL have more parameters.

---

## Poolers

The pooler aggregates per-patch scores into a single bag-level prediction.
Set `pooler_mode: direct` for all non-attention poolers.

### `attention`

Learnable attention weights; the model learns which patches matter.
The only pooler that supports `pooler_mode: attention`.

```yaml
pooler: attention
pooler_mode: attention
attention_hidden_dim: 64
```

**Multi-head attention** is available by setting `attention_num_heads` > 1.
This instantiates a `MultiHeadAttentionPooler` with independent attention heads.
Use `use_attention_diversity_loss` to penalize heads that produce similar maps.

```yaml
pooler: attention
pooler_mode: attention
attention_num_heads: 4
attention_diversity_tau: 0.6
use_attention_diversity_loss: true
lambda_attention_diversity: 0.01
```

### `topk`

Keeps only the top-K highest-scoring patches, then averages them.
Two sub-modes:

**Fixed K** — same absolute number of patches for all proteins:

```yaml
pooler: topk
pooler_mode: direct
topk_mode: fixed
topk_k: 10
```

**Ratio** — fraction of each protein's patches (adapts to protein size):

```yaml
pooler: topk
pooler_mode: direct
topk_mode: ratio
topk_ratio: 0.05    # 5 % of patches
topk_min_k: 1       # floor: always at least 1 patch
topk_max_k: null    # no ceiling (null = disabled)
```

Use `topk_mode: ratio` when protein sizes vary significantly.
Use `topk_min_k` to prevent degenerate tiny bags.

### `max`

Max-pooling over patch scores. Non-parametric; fast.

```yaml
pooler: max
pooler_mode: direct
```

### `gmean`

Geometric mean pooling. Sensitive to very low scores.

```yaml
pooler: gmean
pooler_mode: direct
```

### `lse`

Log-Sum-Exp (smooth max) pooling. Interpolates between mean and max via a
temperature parameter.

```yaml
pooler: lse
pooler_mode: direct
```

---

## Base Config Reference

All keys in `base_config` map directly to training arguments.

### Architecture

| Key | Default | Description |
|---|---|---|
| `model` | `mil_instance` | Model class: `mil_instance`, `mils_instance_mlp`, `mils_hybrid_mlp`, `feature_expert` |
| `emb_dim` | `64` | Patch embedding dimension |
| `rho` | `18` | Radial bins in polar patch grid |
| `theta` | `8` | Angular bins in polar patch grid |
| `n_rotations` | `18` | Rotational augmentations at training time |
| `n_cnn_mlp_layers` | `3` | CNN MLP depth |
| `n_conv_layers` | `2` | Number of convolutional layers |
| `n_conv_filters` | `64` | Convolutional filters |
| `conv_kernel_size` | `3` | Convolutional kernel size |
| `max_patch_batch` | `3000` | Max patches per forward pass (memory control) |
| `dropout_rate` | `0.0` | Dropout probability |
| `init_temperature` | `1.5` | Initial softmax temperature |
| `normalization` | `layer` | Normalization type: `none` (identity), `batch` (BatchNorm), `layer` (LayerNorm), `rms` (RMSNorm), `dyt` (DyT — learnable tanh scale), `derf` (DynamicErfNorm — learnable erf gate) |
| `use_abstract_mixer` | `false` | Enable learnable abstract feature mixing in `feature_expert` |
| `n_abstract_features` | `0` | Number of abstract features K when the mixer is enabled |
| `abstract_mixer_mode` | `concat` | `concat` keeps original features and appends K; `replace` uses only K |
| `abstract_mixer_norm` | `softmax` | Row normalisation for A: `softmax`, `entmax15`, `sparsemax` |
| `abstract_mixer_temperature` | `1.0` | Temperature applied to mixer logits before normalisation |
| `abstract_mixer_use_gates` | `true` | Learn one sigmoid gate per abstract feature |
| `abstract_mixer_gate_l1` | `0.0001` | L1-style penalty on gates |
| `abstract_mixer_entropy_reg` | `0.001` | Entropy penalty that encourages concentrated mixtures |
| `abstract_mixer_diversity_reg` | `0.001` | Soft diversity penalty between similar abstract rows |
| `abstract_mixer_diversity_tau` | `0.6` | Cosine similarity tolerance before diversity penalty is applied |
| `abstract_mixer_eps` | `1e-8` | Numerical epsilon used in logs and cosine normalization |
| `use_pairwise_feature_interactions` | `false` | Add pairwise feature products before abstract mixer |
| `pairwise_interaction_mode` | `concat` | `concat` (keep originals + pairs) or `only` (pairs only) |

### Pooler

| Key | Default | Description |
|---|---|---|
| `pooler` | `attention` | Pooler: `attention`, `topk`, `max`, `gmean`, `lse` |
| `pooler_mode` | `attention` | `attention` (only for attention pooler) or `direct` |
| `attention_hidden_dim` | `64` | Hidden dim of the attention network |
| `attention_num_heads` | `1` | Number of attention heads (>1 triggers `MultiHeadAttentionPooler`) |
| `topk_mode` | `fixed` | `fixed` or `ratio` |
| `topk_k` | `3` | K for `topk_mode: fixed` |
| `topk_ratio` | `null` | Ratio for `topk_mode: ratio` |
| `topk_min_k` | `1` | Minimum K (ratio mode) |
| `topk_max_k` | `null` | Maximum K (ratio mode, null = no cap) |

### Optimisation

| Key | Default | Description |
|---|---|---|
| `lr` | `0.001` | Learning rate |
| `weight_decay` | `0.0001` | L2 regularisation |
| `loss_fn` | `bce` | Loss: `bce`, `bce_logits`, `focal` |
| `focal_alpha` | `0.25` | Focal loss α (class-balance weight; used when `loss_fn: focal`) |
| `focal_gamma` | `2.0` | Focal loss γ (focusing parameter; used when `loss_fn: focal`) |
| `max_epochs` | `1000` | Maximum training epochs |
| `min_epochs` | `0` | Minimum epochs before early stopping |
| `patience` | `20` | Early stopping patience (epochs) |
| `model_output_type` | `probabilities` | `probabilities` or `logits` |
| `use_amp` | `false` | Enable automatic mixed precision (AMP) |
| `amp_dtype` | `none` | AMP dtype: `bf16` (Ampere+), `fp16`, `none` |
| `log_cuda_memory_every_n_steps` | `0` | Print CUDA memory stats every N steps (0 = disabled) |
| `empty_cache_every_n_steps` | `0` | Call `torch.cuda.empty_cache()` every N steps (0 = disabled) |

### Data

| Key | Default | Description |
|---|---|---|
| `root_dir` | — | Root directory of precomputed surface data |
| `train_dataset` | — | Path to `.txt` file listing training protein IDs |
| `validation_dataset` | — | Path to `.txt` file listing validation protein IDs |
| `features` | `masif_base` | Feature group or spec (see Feature Selection) |
| `batch_size` | `32` | Proteins per batch |
| `num_workers` | `0` | DataLoader worker processes (keep low with parallel jobs) |
| `label_source` | `auto` | Label source: `auto`, `iface`, `zn`, `zinc` |
| `normalization_stats_path` | `null` | Path to precomputed normalisation stats |
| `threshold` | `0.5` | Patch-level classification threshold (used for binary metrics) |
| `preload_dataset` | `false` | Load the full dataset into RAM before training (speeds up epochs on fast machines) |
| `patch_vertex_cap` | `null` | Truncate each patch to its K nearest vertices at load time (see Effective Patch Size) |
| `patch_vertex_cap_train` | `null` | Cap for train DatasetSite only (see Separate Train and Eval Patch Size) |
| `patch_vertex_cap_eval` | `null` | Cap for val/eval DatasetSite in `evaluate_checkpoint` |

### Training control

| Key | Default | Description |
|---|---|---|
| `seed` | `null` | Fixed random seed (overridden per-seed by the runner) |
| `deterministic` | `false` | Enable fully deterministic CUDA ops (slower, for reproducibility) |
| `matmul_precision` | `high` | Tensor Core matmul precision: `high`, `medium`, `low` |
| `cudnn_benchmark` | `true` | Enable cuDNN autotuner (faster for fixed input sizes) |
| `skip_training_if_checkpoint_exists` | `true` | Reuse existing checkpoint instead of retraining |
| `recompute_eval_if_missing` | `true` | Run evaluation if the eval dir is missing |
| `force_retrain` | `false` | Retrain even when a checkpoint exists |

### Evaluation

| Key | Default | Description |
|---|---|---|
| `evaluate_after_train` | `true` | Run `evaluate_checkpoint` after training |
| `export_plys` | `false` | Export prediction PLY meshes (slow, needs PLY source files) |

### Regularization Losses

All auxiliary losses are **disabled by default** (`false`). Enable any combination by setting the corresponding `use_*` flag. Each loss adds its weighted contribution to the main loss.

**Supervised contrastive loss** — pulls embeddings of patches from the same class together:

| Key | Default | Description |
|---|---|---|
| `use_contrastive_loss` | `false` | Enable supervised contrastive loss |
| `lambda_contrast` | `0.0` | Weight |
| `contrast_temp` | `0.5` | Temperature |

**Patch smoothness loss** — encourages spatially adjacent patches to have similar scores:

| Key | Default | Description |
|---|---|---|
| `use_patch_smooth_loss` | `false` | Enable patch smoothness loss |
| `lambda_patch_smooth` | `0.0` | Weight |
| `patch_smooth_use_dist` | `true` | Weight by geodesic distance |

**Attention entropy loss** — regularises the attention distribution (attention pooler only):

| Key | Default | Description |
|---|---|---|
| `use_attention_entropy_loss` | `false` | Enable attention entropy regularisation |
| `lambda_attention_entropy` | `0.0` | Weight |

**Negative top-k instance loss** — negative bags should not contain highly positive patches:

| Key | Default | Description |
|---|---|---|
| `use_negative_topk_loss` | `false` | Enable negative top-k loss |
| `lambda_negative_topk` | `0.1` | Weight |
| `negative_topk_frac` | `0.05` | Fraction of patches to penalise |
| `negative_topk_min` | `1` | Minimum k |
| `negative_topk_max` | `50` | Maximum k |

**Positive top-k evidence loss** — positive bags must contain at least some clearly positive patches:

| Key | Default | Description |
|---|---|---|
| `use_positive_topk_loss` | `false` | Enable positive evidence loss |
| `lambda_positive_topk` | `0.1` | Weight |
| `positive_topk_frac` | `0.03` | Fraction considered "evidence" |
| `positive_topk_min` | `1` | Minimum k |
| `positive_topk_max` | `50` | Maximum k |

**Positive background sparsity loss** — positive bags should not predict the whole surface as positive:

| Key | Default | Description |
|---|---|---|
| `use_positive_background_loss` | `false` | Enable background sparsity loss |
| `lambda_positive_background` | `0.02` | Weight |
| `background_exclude_topk_frac` | `0.05` | Top-k fraction excluded from "background" |

**Top/background separation loss** — top patches should stand out from background patches in positive bags:

| Key | Default | Description |
|---|---|---|
| `use_top_background_separation_loss` | `false` | Enable separation loss |
| `lambda_top_background_separation` | `0.05` | Weight |
| `separation_margin` | `1.0` | Hinge margin |
| `separation_topk_frac` | `0.05` | Fraction considered "top" |

**Instance entropy loss** — discourages patch probabilities from staying near 0.5 (forces commitment):

| Key | Default | Description |
|---|---|---|
| `use_instance_entropy_loss` | `false` | Enable instance entropy loss |
| `lambda_instance_entropy` | `0.005` | Weight |

**Noisy-OR auxiliary bag loss** — auxiliary bag prediction from top-k instance probabilities:

| Key | Default | Description |
|---|---|---|
| `use_noisy_or_loss` | `false` | Enable noisy-OR bag loss |
| `lambda_noisy_or` | `0.05` | Weight |
| `noisy_or_topk_frac` | `0.05` | Fraction of patches used |
| `noisy_or_topk_max` | `50` | Maximum k |

**Feature gate entropy loss** — regularises per-feature expert gates (`feature_expert` model only):

| Key | Default | Description |
|---|---|---|
| `use_gate_entropy_loss` | `false` | Enable gate entropy loss |
| `lambda_gate_entropy` | `0.001` | Weight |

**Attention entropy mode** — controls the direction of entropy regularization:

| Key | Default | Description |
|---|---|---|
| `attention_entropy_mode` | `minimize` | `minimize` (concentrate attention), `maximize` (spread attention), or `target` (penalize deviation from `attention_entropy_target`) |
| `attention_entropy_target` | `0.3` | Target normalized entropy in [0,1] when mode is `target` |

**Attention diversity loss** — penalizes multi-head attention heads that produce similar attention maps:

| Key | Default | Description |
|---|---|---|
| `use_attention_diversity_loss` | `false` | Enable multi-head attention diversity loss |
| `lambda_attention_diversity` | `0.01` | Weight |
| `attention_diversity_tau` | `0.6` | Cosine similarity threshold before penalty is applied |
| `attention_num_heads` | `1` | Number of attention heads (>1 triggers `MultiHeadAttentionPooler`) |

**Bag ranking loss** — pairwise ranking loss at bag level for better AUROC:

| Key | Default | Description |
|---|---|---|
| `use_bag_ranking_loss` | `false` | Enable bag-level ranking loss |
| `bag_ranking_weight` | `0.0` | Weight |
| `bag_ranking_margin` | `1.0` | Hinge margin for positive-negative score gap |

**Pairwise feature interactions** — adds products of original features before abstract mixer:

| Key | Default | Description |
|---|---|---|
| `use_pairwise_feature_interactions` | `false` | Enable pairwise feature products (for `feature_expert` model) |
| `pairwise_interaction_mode` | `concat` | `concat` (keep originals + add pairs) or `only` (use only pairs) |

---

## Feature Selection

Features can be specified as a string shortcut or a dict for fine control.

**Shortcut:**

```yaml
base_config:
  features: masif_base   # all 5 base features: shape_index, ddc, hbond, charge, hphob
```

**Only specific features:**

```yaml
base_config:
  features:
    mode: only
    features: [shape_index, ddc]
```

**All except some:**

```yaml
base_config:
  features:
    mode: all_except
    group: masif_base
    exclude: [shape_index, ddc]
```

Available base features: `shape_index`, `ddc`, `hbond`, `charge`, `hphob`.

Zn v2 features can be selected individually as long as the precompute root was
created with `--zn-surface-features-v2` and the requested names are present in
`precompute/_input_feat_names.npy`.

**Base plus one explicit Zn v2 feature:**

```yaml
base_config:
  features:
    mode: all
    group: masif_base
    include: [zn_lewis_strict]
```

**Only one Zn v2 feature:**

```yaml
base_config:
  features:
    mode: only
    features: [ched_constellation_score]
```

**Base plus any custom subset:**

```yaml
base_config:
  features:
    mode: all
    group: masif_base
    include: [zn_lewis_strict, ched_constellation_score]
```

Available Zn v2 feature names: `zn_lewis_strict`, `zn_N_density`,
`zn_O_density`, `zn_S_density`, `zn_ched_density`, `zn_specificity_ratio`,
`ca_local_compactness`, `ched_ca_compactness`,
`ched_constellation_score`, and the `aaidx_*` channels if AAindex was enabled.

The loader reads a single feature tensor, `precompute/_input_feat.npy`, and uses
`precompute/_input_feat_names.npy` to map feature names to columns. Ground-truth
labels such as `_zn_labels.npy`, `zn_label`, or `zn_labels` are never valid input
features.

---

## Parallel Execution

Runs multiple seeds/configurations using spawned worker processes. On Python
versions that support `max_tasks_per_child`, every seed receives a fresh
process and CUDA context. Older versions safely reuse workers without
reconfiguring PyTorch's process-global inter-op pool.

```yaml
parallel:
  enabled: true
  gpus: [0, 1]       # logical GPU indices visible to the process (0 = first visible)
  jobs_per_gpu: 1    # concurrent training processes per GPU
  continue_on_failure: true   # keep running if one seed fails
```

`max_workers = len(gpus) × jobs_per_gpu`. Jobs are assigned to GPUs in
round-robin order.

**Practical guidance:**

- `jobs_per_gpu: 1` is the safe default for full training runs
- values above `1` are supported, but require explicit GPU-memory and CPU-thread budgeting
- Each seed writes stdout/stderr to `seed_dir/train/train.log`
- Config summaries are written incrementally as each config's seeds complete
- `--resume` skips only fully completed seeds; failed, stalled, or evaluation-incomplete seeds are repaired

**Serial mode with GPU rotation** (no parallelism, but uses both GPUs in turns):

```yaml
parallel:
  enabled: false
  gpus: [0, 1]
  jobs_per_gpu: 1
```

---

## Dataset Cache

Copies (hard-links) the precompute files to a fast local directory to avoid
repeated NFS reads.

```yaml
dataset_cache:
  mode: local_disk         # none | local_disk | shm
  cache_dir: /tmp/masif_cache
  cache_readonly: true     # reuse existing cache without rebuilding
```

| Mode | Description |
|---|---|
| `none` | No caching; reads directly from `root_dir` |
| `local_disk` | Hard-links files to `cache_dir` on first run; reuses on subsequent runs |
| `shm` | Like `local_disk` but uses `/dev/shm` (RAM) for maximum I/O speed |
| `memory` | Placeholder; per-process dataset LRU (controlled by the Dataset class) |
| `memmap` | Placeholder; memory-mapped file reads |

---

## Evaluation — Vertex Pooling

Multi-strategy post-hoc patch→vertex pooling to compute protein-level metrics
using different aggregation strategies.

```yaml
evaluation:
  evaluate_after_train: true
  export_plys: false
  vertex_pooling:
    enabled: true
    strategies: [mean, max, median, noisy_or, logit_mean]
    threshold: 0.5          # binary threshold for vertex-level metrics
    topk: 3                 # k for topk_mean / bottomk_mean strategies
    trimmed_ratio: 0.1      # trimming ratio for trimmed_mean (must be in [0, 0.5))
    gaussian_sigma: auto    # sigma for weighted_mean_by_gaussian_distance
    softmax_temperature: 0.1  # temperature for softmax_weighted_mean
```

**All available strategies:**

| Strategy | Description |
|---|---|
| `mean` | Arithmetic mean of patch scores per vertex |
| `max` | Maximum patch score |
| `min` | Minimum patch score |
| `median` | Median of patch scores |
| `center` | Score of the center patch only |
| `weighted_mean_by_distance` | Mean weighted by inverse geodesic distance |
| `weighted_mean_by_gaussian_distance` | Gaussian-weighted mean (sigma = `gaussian_sigma`) |
| `topk_mean` | Mean of top-k highest scores (k = `topk`) |
| `bottomk_mean` | Mean of bottom-k lowest scores |
| `trimmed_mean` | Mean excluding top/bottom `trimmed_ratio` fraction |
| `noisy_or` | Noisy-OR combination: `1 − ∏(1 − pᵢ)` |
| `logit_mean` | Mean in logit space, then sigmoid |
| `vote_majority` | Majority vote (fraction of patches above threshold) |
| `vote_fraction` | Fraction of patches above threshold (raw) |
| `percentile_75` | 75th percentile of patch scores |
| `percentile_90` | 90th percentile of patch scores |
| `softmax_weighted_mean` | Softmax-weighted mean (temperature = `softmax_temperature`) |
| `confidence_weighted_mean` | Weighted by distance from 0.5 (confident patches dominate) |

When enabled, results are written to `seed_dir/eval/vertex_pooling/`:
- `vertex_pooling_metrics_per_protein.csv` — one row per protein per strategy
- `vertex_pooling_metrics_summary.csv` — aggregated over proteins, one row per strategy
- Per-strategy metrics (`vp_{strategy}_auroc`, `vp_{strategy}_auprc`, etc.) are
  included in `seed_result.json` and propagated to `aggregate_summary.json`

**Metric clarification:**

| Metric | Level | How computed |
|---|---|---|
| `patch_auprc` | Vertex/patch | Global AUPRC across all patches in all proteins concatenated |
| `vp_{strategy}_auprc` | Protein | Mean of per-protein AUPRCs using pooled vertex predictions |
| `bag_auprc` | Protein | AUPRC using the model's direct bag-level output |

These three measure different things and will not match each other.

---

## Effective Patch Size — `patch_vertex_cap`

Each precomputed patch contains up to 200 vertices, sorted by geodesic distance from the center.
`patch_vertex_cap` truncates that list to the K nearest vertices **at load time**, so the model
only sees a smaller local neighbourhood. No dataset reprocessing is needed.

**Single run with a fixed cap:**

```yaml
base_config:
  patch_vertex_cap: 50   # each patch uses only its 50 nearest vertices
```

**Sweep over effective patch sizes:**

```yaml
experiment_name: patch_size_sweep
experiment_type: sweep

base_config:
  model: mil_instance
  pooler: topk
  pooler_mode: direct
  topk_mode: ratio
  topk_ratio: 0.05
  root_dir: /data/precompute
  train_dataset: /data/datasets/train.txt
  validation_dataset: /data/datasets/val.txt
  max_epochs: 200
  patience: 20

seeds: [1, 2, 3]

sweep:
  variable: patch_vertex_cap
  values: [200, 150, 100, 75, 50, 25, 10, 5, 1]

evaluation:
  evaluate_after_train: true
  vertex_pooling:
    enabled: true
    strategies: [mean, max, noisy_or]
```

`patch_vertex_cap: 200` is equivalent to no cap (the precomputed maximum). Use `null` or omit
the key entirely to leave patches unmodified.

**What gets truncated:** `input_feat`, `rho_coords`, `theta_coords`, `mask`, and the geodesic
graph arrays are all sliced to `[:K]` per patch. The model's CNN aggregates over the V dimension
so any cap value is shape-compatible without recompiling or changing the architecture.

**Outputs:** `patch_vertex_cap` is written to `evaluation_summary.json`. When vertex pooling is
enabled, `vertex_pooling_config.json` additionally records:

| Field | Description |
|---|---|
| `effective_mean_patch_size` | Mean number of valid vertices per patch (after cap) |
| `effective_std_patch_size` | Standard deviation |
| `effective_min_patch_size` | Minimum across all patches |
| `effective_max_patch_size` | Maximum across all patches |
| `truncated_patch_ratio` | Fraction of patches that had more neighbors than the cap |

---

## Separate Train and Eval Patch Size — `patch_vertex_cap_train` / `patch_vertex_cap_eval`

The `patch_vertex_cap` key sets the same cap for both training and evaluation.
If you want to **decouple** the two — e.g. train with more context and evaluate
with a tighter local neighbourhood — use the dedicated keys:

| Key | Applies to |
|---|---|
| `patch_vertex_cap_train` | `train` DatasetSite (and val during early-stopping) |
| `patch_vertex_cap_eval` | `val/eval` DatasetSite used by `evaluate_checkpoint` |
| `patch_vertex_cap` | Legacy: sets both if the specific keys are absent |

**Example — train with full patches, evaluate locally:**

```yaml
base_config:
  patch_vertex_cap_train: 200   # full patches during training
  patch_vertex_cap_eval:  50    # local neighbourhood during evaluation
```

**Grid experiment — sweep both axes:**

```yaml
experiment_name: patch_cap_train_eval_matrix
experiment_type: grid

base_config:
  model: mil_instance
  pooler: topk
  pooler_mode: direct
  topk_mode: ratio
  topk_ratio: 0.05
  dropout_rate: 0.15
  lr: 0.0001
  rho: 4
  theta: 4
  emb_dim: 64
  n_rotations: 4
  root_dir: /data/precompute
  train_dataset: /data/datasets/train.txt
  validation_dataset: /data/datasets/val.txt
  max_epochs: 200
  patience: 20

seeds: [1, 2, 3]

grid:
  patch_vertex_cap_train: [200, 100, 50]
  patch_vertex_cap_eval:  [200, 100, 50, 25]

evaluation:
  evaluate_after_train: true
  vertex_pooling:
    enabled: true
    strategies: [mean, max, noisy_or]
```

**Simpler sweep — fixed train, variable eval:**

```yaml
experiment_type: sweep

base_config:
  patch_vertex_cap_train: 200

sweep:
  variable: patch_vertex_cap_eval
  values: [200, 150, 100, 75, 50, 25, 10, 5, 1]
```

**Important notes:**

- During training the val DatasetSite (used for early-stopping) uses `patch_vertex_cap_train`
  so there is no distribution shift within the training loop.
- `evaluate_checkpoint` uses `patch_vertex_cap_eval` for inference, vertex pooling, and PLY export.
- `evaluation_summary.json` records both `patch_vertex_cap_train` and `patch_vertex_cap_eval`.
- A warning is printed when the two caps differ:
  `[EVAL][WARN] Distribution shift: model trained with patch_vertex_cap_train=200 but evaluating with patch_vertex_cap_eval=50.`
- Normalization is **not** affected by the cap: per-feature means/stds are computed once from
  the full dataset and applied element-wise regardless of how many vertices are loaded.

**Re-evaluating an existing checkpoint with a different eval cap:**

```bash
python scripts/evaluate_checkpoint.py \
    --run_dir /results/my_experiment/configs/c0001/seeds/seed1/train \
    --patch_vertex_cap_eval 25 \
    --vertex_pooling \
    --export_plys
```

Output is written to `validation_predictions_evalCap25/` so it never overwrites
results from other cap values. To specify a custom path use `--output_dir`.

---

## Re-evaluating Existing Checkpoints

To run evaluation on already-trained models without retraining:

```yaml
base_config:
  skip_training_if_checkpoint_exists: true
  recompute_eval_if_missing: true
  # optionally add vertex_pooling_config here
```

Run with `--resume` to skip seeds that already have complete evaluation results
and repair seeds whose training, evaluation, vertex pooling, or PLY export was
left incomplete.

---

## Generating PLYs After an Experiment

If an experiment was trained with PLY export disabled, use `scripts/generate_plys.py`.
The script processes an experiment suite, reads `aggregated/best_seed.json` for
each config, loads the best seed checkpoint, runs evaluation, and writes one PLY
per validation protein.

For Zn v2 feature experiments, the script uses the feature list stored in
`hparams.json` and the channel names stored in `precompute/_input_feat_names.npy`.
This means the exported PLYs include the same feature channels used by the model,
including `zn_lewis_strict`, `zn_N_density`, `zn_O_density`, `zn_S_density`,
`zn_ched_density`, `zn_specificity_ratio`, AAindex channels,
`ca_local_compactness`, `ched_ca_compactness`, and
`ched_constellation_score` when those channels exist in `_input_feat.npy`.

Basic command:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0
```

If the suite was trained with absolute Linux paths and you are running from a
different path, override the data root and validation list:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --root-dir /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000 --val-dataset /home/davidi.lubian/modern_masif/data/datasets/Zn/val.txt --normalization-stats-path /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000/normalization_stats.json --dataset val --gpu 0
```

To regenerate PLYs even if vertex-pooling metrics already exist:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0 --force
```

To restrict the export to specific configs:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --configs cfg_000 cfg_003 --dataset val --gpu 0
```

Output is written under each config:

```text
trained_models/experiment_suites/<suite>/runs/<cfg>/ply_exports/vertex_pooling/per_protein_vertex_ply/
```

The generated PLY scalar fields include:

- `feat_<feature_name>`: input feature channels copied from `_input_feat.npy`.
- `gt`: vertex label when available.
- `pred_patch_center`: score assigned to the center vertex of each patch.
- `pred_vertex_<strategy>`: vertex-level score after a pooling strategy.
- `pred_bin_<strategy>`: thresholded vertex prediction.
- `error_<strategy>`: vertex-level confusion/error code for visual debugging.

---

## Output Structure

```text
trained_models/experiment_suites/<experiment_name>/
  suite_config.json           # copy of the input YAML
  suite_metadata.json         # run metadata (date, n_configs, seeds)
  experiment.pid              # present only while the suite is running
  experiment_index.csv        # one row per config (no seed info)
  all_seed_results.csv        # one row per (config, seed)
  config_level_summary.csv    # one row per config (aggregated over seeds)

  runs/<config_id>/
    config.json               # full hyperparameter dict for this config
    config_metadata.json      # varied parameters, feature selection
    seed_summary.csv          # all seeds for this config
    aggregate_summary.json    # mean / std / best across seeds
    seeds/seed_<n>/
      train/                  # Lightning checkpoints, logs, hparams
      eval/                   # evaluation_summary.json, bag_predictions.csv
        vertex_pooling/       # (if enabled)
      seed_result.json        # all metrics for this seed
      train/
        train.log             # stdout/stderr for this seed

  analysis_ready/
    all_seed_results.csv      # flat table, easy to load in pandas
    config_level_summary.csv
    best_configs.csv          # top 25 configs sorted by patch_auroc
```

Load results in Python:

```python
import pandas as pd
df = pd.read_csv("trained_models/experiment_suites/my_exp/analysis_ready/all_seed_results.csv")
summary = pd.read_csv("trained_models/experiment_suites/my_exp/analysis_ready/config_level_summary.csv")
```
