# NNAF Zn Dataset Builder - Official Documentation

## Table of Contents

1. [Overview](#1-overview)
2. [Why dataset construction is separated from preprocessing](#2-why-dataset-construction-is-separated-from-preprocessing)
3. [Biological problem: Zn-binding proteins](#3-biological-problem-zn-binding-proteins)
4. [What is a positive protein-](#4-what-is-a-positive-protein)
5. [What is a clean negative protein-](#5-what-is-a-clean-negative-protein)
6. [Candidate search](#6-candidate-search)
7. [Temporary candidate processing](#7-temporary-candidate-processing)
8. [Metrics extracted per candidate](#8-metrics-extracted-per-candidate)
9. [Pre-label vs label-derived metrics](#9-pre-label-vs-label-derived-metrics)
10. [Bias mitigation strategy](#10-bias-mitigation-strategy)
11. [Bias score and formulas](#11-bias-score-and-formulas)
12. [Split construction](#12-split-construction)
13. [Replacement / greedy selection strategy](#13-replacement--greedy-selection-strategy)
14. [Disk usage strategy](#14-disk-usage-strategy)
15. [Parallel execution](#15-parallel-execution)
16. [Output files](#16-output-files)
17. [Reports and figures](#17-reports-and-figures)
18. [How to run](#18-how-to-run)
19. [How to interpret the output](#19-how-to-interpret-the-output)
20. [How to run final preprocessing afterwards](#20-how-to-run-final-preprocessing-afterwards)
21. [Limitations](#21-limitations)
22. [Troubleshooting](#22-troubleshooting)

---

## 1. Overview

The NNAF Zn Dataset Builder is the **single official tool** for constructing
balanced Zn-positive/Zn-negative protein datasets for surface-based machine
learning. It replaces the previous two-step workflow (preprocess everything ->
select afterwards) with a **streaming, iterative** approach:

1. **Query** candidate protein IDs from RCSB PDB or user-provided lists.
2. **Screen** each candidate temporarily: download the PDB, optionally generate
   a temporary molecular surface, extract ~50 lightweight numeric metrics, and
   **delete all heavy temporary files**.
3. **Filter** candidates by chemical validity, quality tiers, and text-based
   metal-binding checks.
4. **Select** a balanced train/val/test set using configurable matching
   strategies. Three strategies are available:
   - **nearest-neighbor**: each positive protein is paired with the single
     most similar negative (by numerical distance across balance variables);
     matched pairs stay together in the same split.
   - **greedy**: candidates are randomly shuffled and the first N of each
     class are taken; optionally, later candidates can replace earlier ones
     if they improve the overall balance score.
   - **matched pairs**: positives and negatives are grouped by coarse
     categories of size and chain count, then paired within each group.
   These strategies are explained in detail in [Section 10](#10-bias-mitigation-strategy).
5. **Audit** bias through Standardized Mean Differences (SMD) and a composite
   BiasScore. Replace poorly matched candidates when possible.
6. **Generate** protein ID lists (`train.txt`, `val.txt`, `test.txt`),
   comprehensive Markdown reports, diagnostic figures, and machine-readable
   manifests.

The official entry point is:

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 150 --val-size 100 --test-size 100 --workers 8
```

---

## 2. Why dataset construction is separated from preprocessing

In the previous workflow, the pipeline was:

```
Query many candidates -> Preprocess ALL of them (surfaces, features, patches)
-> Analyze biases -> Split into train/val/test
```

This had several problems:

- **Disk usage**: fully preprocessing 10,000 candidates could require hundreds
  of GB and days of compute.
- **Hard limits**: because disk was finite, only a fixed number of candidates
  could be explored.
- **Late bias detection**: biases were discovered after committing to full
  preprocessing.
- **Wasted work**: if the dataset needed rebalancing, preprocessing had to be
  partially redone.

The new approach separates two distinct phases:

| Phase | Tool | Input | Output |
|---|---|---|---|
| **1. Dataset construction** | `build_zinc_dataset.py` | Candidate queries / lists | `train.txt`, `val.txt`, `test.txt`, reports |
| **2. Full preprocessing** | `preprocess_data.py` | Final protein lists | Surfaces, features, patches, labels |

**Phase 1** decides *which* proteins to use. It uses temporary lightweight
processing and keeps only numerical profiles (~1 KB per candidate).

**Phase 2** converts the chosen proteins into model-ready files. It only runs
on the final selected set (typically 200-500 proteins).

---

## 3. Biological problem: Zn-binding proteins

### 3.1 Proteins, residues, and atoms

A **protein** is a chain (or several chains) of **amino acids**. Each amino
acid in the chain is called a **residue**. Each residue is made of **atoms**
(carbon, nitrogen, oxygen, sulfur, etc.).

A protein is identified by a PDB code like `1ABC`. If a specific chain is
selected, the identifier is `1ABC_A`.

### 3.2 Zinc binding

A **zinc ion** (Zn^2+) can bind to a protein. It does not bind to an entire
residue as a single object. Instead, it is **coordinated** by several atoms
from nearby residues - typically nitrogen (N), oxygen (O), or sulfur (S) atoms.

Common Zn-coordinating residues include:

- **CYS** (cysteine) - provides sulfur (S)
- **HIS** (histidine) - provides nitrogen (N)
- **ASP** (aspartate) - provides oxygen (O)
- **GLU** (glutamate) - provides oxygen (O)

These are sometimes abbreviated as **CHED** residues.

### 3.3 Why this matters for machine learning

The ML model does **not** see atoms directly. It sees a **molecular surface**
- a triangulated mesh (a set of connected triangles, like a 3D fishing net)
wrapping around the protein. Each triangle corner is called a **vertex**,
and the model makes predictions about each vertex. The question is:

> Given a surface mesh, which regions are associated with Zn binding-

To answer this, we need:
- **Positive examples**: proteins where Zn is present and its binding site
  can be mapped onto the surface.
- **Negative examples**: proteins without Zn, matched to positives by
  structural properties so the model does not cheat using size or chain count.

---

## 4. What is a positive protein?

A **positive candidate** is a protein that contains evidence of a Zn binding
site. The builder applies the following criteria:

### 4.1 Source

Positive candidates come from:
- **RCSB queries**: protein-only entries containing a Zn non-polymer component
  (`nonpolymer_comp_id = ZN`). The query tries multiple Zn attribute paths for
  robustness against different PDB annotation styles.
- **User-provided lists**: text files (one ID per line) or CSV files with
  pre-existing metrics.

### 4.2 Zn detection

The builder parses the PDB file and looks for:
- `HETATM` records with element `ZN`, residue name `ZN`, or atom name `ZN`.
- Minimum **occupancy** of 0.5 (configurable via `min_zn_occupancy` in the
  YAML config).

### 4.3 Coordination check

To be biologically meaningful, a Zn ion must be **coordinated** - that is,
held in place by chemical interactions with nearby protein atoms. The builder
checks three conditions for a **valid site**:

- At least **2 coordinating residues** (distinct amino acids) have atoms
  within `coordination_distance` Å of the Zn (default 2.8 Å, roughly the
  length of a Zn-N or Zn-S bond).
- At least **2 coordinating atoms** are **donor elements**: N (nitrogen),
  O (oxygen), or S (sulfur). These elements can donate electron density to
  Zn, forming a stable interaction.
- At least one protein heavy atom (non-hydrogen) exists within
  `nearby_protein_distance` Å (default 4.0 Å). This rejects Zn ions that
  float far from the protein - typically crystallization artifacts, not
  real binding sites.

Parameters in `configs/dataset/zinc_dataset.yaml`:
```yaml
screening:
  min_zn_occupancy: 0.5
  coordination_distance: 2.8
  min_coordinating_residues: 2
  min_coordinating_atoms: 2
  donor_elements: ["N", "O", "S"]
```

### 4.4 Quality tiers

Positive candidates are classified by the nature of their Zn sites:

| Tier | Condition | Meaning |
|---|---|---|
| `high_confidence` | 10 <= positive vertices <= 20% of surface | Well-defined site |
| `small_site` | Fewer than 10 hard-positive vertices | Real but small site; harder to learn |
| `large_site` | More than 20% of surface is positive | Possible crystallization artifact |
| `multi_site` | Multiple valid Zn sites | Protein binds Zn in several places |

The `quality_profile` setting controls which tiers are accepted:
- `strict`: only `high_confidence`
- `balanced`: excludes `large_site` (recommended)
- `relaxed`: accepts all tiers

---

## 5. What is a clean negative protein?

A **clean negative** is a protein that, as far as we can determine from the
PDB record, does **not** contain Zn or other metals, and is not annotated as
metal-binding.

### 5.1 Source

Negative candidates come from:
- **RCSB queries**: protein-only entries with `nonpolymer_entity_count = 0`
  (no non-polymer components at all).
- **User-provided lists**.

### 5.2 Filters applied

Each negative candidate is checked:

1. **Zn presence**: if `has_zn` is true or `n_zn_total > 0`, the candidate
   is rejected. Reason: `negative_contains_zn_in_structure`.

2. **Metal presence**: if `contains_metal` / `has_metal` flags are true, the
   candidate is rejected. Reason: `negative_contains_metal`.

3. **Text annotation filter** (enabled by default): the PDB header, title,
   compound, and source fields are searched for suspicious terms:

   ```
   zinc, zn, metal-binding, metal binding, metalloprotein, metalloenzyme,
   zinc finger, metalloprotease, metallopeptidase, zinc-dependent, metal-dependent
   ```

   A match means the structure is annotated as metal-related, making it risky
   as a negative example. Reason: `negative_suspicious_text_annotation`.

   Disable with `--no-negative-text-filter` if you are certain.

### 5.3 Important caveat

These filters reduce the risk of mislabeled negatives, but they do **not**
prove that a protein can never bind Zn. Some proteins may bind Zn under
specific conditions not captured in the PDB record. This is an inherent
limitation of using structural databases for negative examples.

---

## 6. Candidate search

### 6.1 RCSB PDB Search API

The builder queries the [RCSB Search API v2](https://search.rcsb.org/) to
obtain candidate protein IDs. Two queries are used:

**Positive query:**
```
Protein-only entries AND Zn non-polymer component present
```
The query tries multiple Zn attribute paths for robustness:
- `rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id`
- `pdbx_entity_nonpoly.comp_id`
- `rcsb_nonpolymer_instance_annotation.comp_id`

**Negative query:**
```
Protein-only entries AND nonpolymer_entity_count = 0
```

### 6.2 Batch control

| Parameter | Default | Meaning |
|---|---|---|
| `query_batch_size` | 1000 | IDs per API call |
| `max_positive_query_batches` | 5 | Max batches for positives |
| `max_negative_query_batches` | 5 | Max batches for negatives |

With defaults: up to 5,000 positive and 5,000 negative IDs are queried.

### 6.3 Alternative sources

Instead of (or in addition to) RCSB queries, you can provide:

- **`--dataset-summary`**: path to a `dataset_summary.csv` from a previous
  NNAF preprocessing run. Rows must contain pre-label metrics.
- **`--positive-candidates`**: text file (one ID per line) or CSV with
  positive candidates.
- **`--negative-candidates`**: text file or CSV with negative candidates.

---

## 7. Temporary candidate processing

For candidates that come from RCSB queries (which provide only IDs, not
metrics), the builder performs **temporary lightweight processing**:

### 7.1 Per-candidate workflow

1. **Create isolated temporary directory**: `_tmp/candidates/<pdb_id>_<uuid>/`
2. **Download PDB** from RCSB (~1-5 MB).
3. **Parse PDB** to extract atomic-level metadata:
   - Atom counts, residue counts, chain IDs
   - Zn presence, metal presence
   - Header text for annotation filtering
   - Approximate Zn coordination statistics
4. **Optional: generate temporary surface** (if `surface_backend: masif`):
   - Run **MSMS** (Michel Sanner's Molecular Surface) to generate a
     **solvent-excluded surface** - imagine rolling a water-sized ball over
     the protein atoms; the surface is where the ball touches. This is more
     realistic than a simple sphere-based surface because it accounts for
     crevices and pockets that a small molecule could access.
   - Run **APBS** (Adaptive Poisson-Boltzmann Solver) to compute the
     **electrostatic charge** at each surface point - how positive or
     negative the local electric field is.
   - Extract **shape index** (a number describing whether the surface is
     convex like a dome, concave like a bowl, or flat), **DDC** (Distance-
     Dependent Curvature, which measures how sharply the surface bends at
     different scales), **hydrophobicity** (how water-repelling each region
     is), and **HBond** (hydrogen bond donor/acceptor propensity).
   - Compute **concavity** (how pocket-like each surface region is),
     surface area, and mesh density.
   - The surface is stored as a **PLY file** (a standard 3D mesh format
     listing vertices, their positions, and the triangles connecting them).
5. **Extract lightweight profile** (~50 fields, ~1 KB).
6. **Delete all heavy temporary files**: PDB, PLY, MSMS outputs, APBS outputs,
   work directories.
7. **Keep only the profile** in the candidate manifest.

### 7.2 Temporary file policy

| Flag | Effect |
|---|---|
| (default) | Delete everything after extracting metrics |
| `--keep-temp` | Keep all temporary directories (debugging) |
| `--keep-temp-failures` | Keep only directories for failed candidates |

### 7.3 Surface backend

| Backend | Description |
|---|---|
| `masif` | Full MSMS + APBS surface generation. Requires external tools (MSMS, APBS, pdb2pqr, multivalue). Produces accurate shape/concavity metrics. |
| `none` | Skip surface generation entirely. Only PDB-level metrics (n_atoms, n_residues, n_chains) are available. Shape/concavity/charge metrics will be missing. |

Set via `--surface-backend` or `screening.surface_backend` in the YAML config.

---

## 8. Metrics extracted per candidate

Each candidate profile includes the following metrics. Metrics marked with *
require surface generation (`surface_backend: masif`).

### A. Size / structure metrics

These measure how big and complex the protein is. A model could cheat by
classifying large proteins as one class and small proteins as another, so
these are used for bias control.

| Metric | Description | Requires surface- |
|---|---|---|
| `n_atoms` | Number of protein heavy (non-hydrogen) atoms | No |
| `n_residues` | Number of unique amino acid residues | No |
| `n_chains` | Number of separate protein chains (subunits) | No |
| `chain_ids` | Comma-separated chain identifiers (e.g., "A,B") | No |
| `sequence_lengths` | Per-chain sequence lengths (e.g., "A=250,B=180") | No |
| `n_vertices` | Number of points making up the surface mesh * | Yes |
| `n_faces` | Number of triangles in the surface mesh * | Yes |
| `surface_area` | Approximate total surface area in Å^2 * | Yes |
| `mesh_density` | Average vertices per unit area - higher values mean a finer, more detailed mesh * | Yes |

### B. Patch-related metrics

A **patch** is a small circular neighborhood around a surface vertex - think
of pressing a cookie-cutter of radius ~9 Å onto the surface and collecting
all vertices inside. Patches are the input unit for MaSIF-style models.
These metrics describe patch quality across the protein.

| Metric | Description | Requires surface- |
|---|---|---|
| `mean_patch_size` | Average number of vertices inside a patch * | Yes |
| `mean_patch_effective_radius` | Average actual radius reached before hitting the vertex limit (max ~9 Å) * | Yes |
| `truncated_patch_fraction` | Fraction of patches that hit the max-vertices limit (200) and were cut off * | Yes |

### C. Geometry / morphology metrics

These describe the 3D shape of the protein surface - whether it is smooth or
bumpy, flat or pocketed. Zn-binding often occurs in concave pockets, but a
model should learn this from local geometry, not from global averages.

| Metric | Description | Requires surface- |
|---|---|---|
| `mean_shape_index` | Average shape index: +1 = convex (dome), 0 = flat, -1 = concave (bowl). Describes local surface bending independent of scale. * | Yes |
| `mean_ddc` | Average distance-dependent curvature: how sharply the surface bends, computed at multiple distance scales. Captures both fine texture and broad shape. * | Yes |
| `mean_concavity` | Mean local concavity: how pocket-like each vertex's neighborhood is, on average. Higher values = more pockets. * | Yes |
| `max_concavity` | Maximum concavity anywhere on the surface. Identifies the deepest pocket. * | Yes |
| `fraction_vertices_high_concavity` | Fraction of surface vertices whose concavity exceeds the 90th percentile. Measures how much of the surface is pocket-like. * | Yes |

### D. Physicochemical feature metrics

These describe chemical properties computed at each surface vertex, then
averaged across the whole protein. They capture whether the surface is
charged, sticky for water, or capable of forming hydrogen bonds.

| Metric | Description | Requires surface- |
|---|---|---|
| `mean_charge` | Mean electrostatic charge across all surface vertices (computed by APBS). Negative = acidic surface; positive = basic surface. * | Yes |
| `mean_hbond` | Mean hydrogen bond propensity: how capable each surface point is of forming H-bonds (a key interaction for ligand binding). * | Yes |
| `mean_hphob` | Mean hydrophobicity: how water-repelling each surface point is. Hydrophobic patches tend to cluster in binding interfaces. * | Yes |

### E. Zn-specific quality metrics (positives only)

| Metric | Description | Requires surface- |
|---|---|---|
| `n_zn_total` | Total Zn atoms found | No |
| `n_valid_zn_sites` | Zn sites passing coordination filters * | Yes |
| `n_rejected_zn_sites` | Zn sites rejected by filters * | Yes |
| `n_coordinating_residues` | Residues coordinating Zn | No |
| `n_coordinating_atoms` | Donor atoms coordinating Zn | No |
| `n_positive_vertices_hard` | Vertices labeled as hard-positive * | Yes |
| `positive_vertex_fraction_hard` | Fraction of surface that is hard-positive * | Yes |
| `positive_quality_tier` | Quality tier assignment | - |

### F. Identity and tracking

| Metric | Description |
|---|---|
| `protein_id` | Canonical protein identifier |
| `pdb_id` | PDB code |
| `binary_label` | 1 = positive, 0 = negative |
| `candidate_status` | Current status in the pipeline |
| `sequence_hash` | SHA-1 hash of concatenated chain sequences |
| `split` | Assigned split (train/val/test) after selection |

---

## 9. Pre-label vs label-derived metrics

This distinction is **fundamental** to unbiased dataset construction.

### 9.1 Pre-label metrics

**Definition**: metrics that exist and can be computed **before** knowing
whether a protein is positive or negative. They are measurable on both classes.

These metrics can be safely compared between positives and negatives. They
can reveal **bias shortcuts** and can be used for **matching and balancing**.

Examples: `n_atoms`, `n_residues`, `n_chains`, `n_vertices`, `surface_area`,
`mean_concavity`, `mean_shape_index`, `mean_ddc`, `mean_charge`, `mean_hphob`.

### 9.2 Label-derived metrics

**Definition**: metrics that only exist or only make sense **after** knowing
the Zn label. They depend on the presence and location of Zn.

These metrics must **never** be used for matching positives to negatives.
Using them would force negatives to "look like" they have Zn sites, which is
nonsensical. They are **audit-only**: reported in tables and figures but
never affecting selection.

Examples: `n_valid_zn_sites`, `n_positive_vertices_hard`,
`positive_vertex_fraction_hard`, `mean_soft_label`, `max_soft_label`,
`mean_concavity_near_Zn`.

### 9.3 Why this matters

> It would make no sense to require negatives to have `n_valid_zn_sites`
> similar to positives - negatives have no Zn by construction.

The builder **automatically rejects** label-derived variables from hard/soft
balance lists. If you accidentally place them there, the configuration
validator raises an error before any processing begins.

### 9.4 Configuration

In `configs/dataset/zinc_dataset.yaml`:

```yaml
bias:
  hard_balance:    # Must be well-balanced (|SMD| < 0.1 goal)
    - n_atoms
    - n_residues
    - n_chains
    - n_vertices
    - surface_area

  soft_balance:    # Should be reasonably balanced (|SMD| < 0.2 goal)
    - mesh_density
    - mean_patch_size
    - mean_concavity
    - mean_shape_index
    - mean_ddc
    - mean_charge
    - mean_hphob

  audit_only:      # Reported, never used for selection
    - mean_hbond
    - n_valid_zn_sites
    - n_positive_vertices_hard
    - positive_vertex_fraction_hard
    - mean_soft_label
    - max_soft_label
    - mean_concavity_near_Zn
    - max_concavity_near_Zn
```

---

## 10. Bias mitigation strategy

### 10.1 What we are trying to prevent

The builder does **not** attempt to make positives and negatives identical.
Some differences are real biology (e.g., Zn sites tend to occur in concave
regions). Eliminating all differences would remove the signal we want to learn.

The goal is to prevent **trivial shortcuts** that would let a model classify
proteins without learning Zn-binding patterns:

| Dangerous shortcut | Why it is a problem |
|---|---|
| Positives always small, negatives always huge | Model learns to classify by size, not Zn |
| Positives have 1 chain, negatives have 5 chains | Model learns to count chains |
| Train and test have completely different size distributions | Model cannot generalize |
| Negatives have zero concavity, positives have extreme concavity | Model uses concavity as proxy |

### 10.2 Variable roles

| Role | Behavior | Example variables |
|---|---|---|
| `hard_balance` | Large SMD triggers active replacement | n_atoms, n_chains, n_vertices, surface_area |
| `soft_balance` | Moderate SMD tolerated; used as tiebreaker | mean_concavity, mean_charge, mean_shape_index |
| `audit_only` | Reported, never affects selection | n_valid_zn_sites, positive_vertex_fraction_hard |
| `ignored` | Not computed, not reported | (none by default) |

### 10.3 Matching strategies - detailed explanation

Three algorithms control how positives and negatives are paired for splits.
Each is a different trade-off between balance quality, speed, and robustness.

#### nearest_neighbor (recommended)

**How it works, step by step:**
1. For every candidate, take the values of all balance variables (n_atoms,
   n_chains, surface_area, mean_concavity, etc.) and put them in a vector -
   a list of numbers, like a coordinate in multi-dimensional space.
2. **Robustly scale** each variable: subtract the median and divide by the
   interquartile range (IQR). This prevents variables with large numeric
   ranges (like n_atoms, which can be 500-10,000) from dominating variables
   with small ranges (like shape_index, -1 to +1).
3. For each positive protein (processed in random order), find the single
   **closest unmatched negative** by Euclidean distance in this scaled space.
4. The positive and its matched negative form an indivisible **pair**.
5. Pairs are sorted by matching distance (closest first) and assigned to
   train/val/test as units, ensuring each split gets the best-matched pairs.

**Why it works well:** Pairs are tightly matched, so within each split
positives and negatives have similar structural profiles. The bias between
classes is minimized.

**Limitation:** If the negative pool is small, the last few positives may get
poor matches (the best negatives are already taken).

#### matched_pairs (coarse binning)

**How it works, step by step:**
1. Independently group positives and negatives into **coarse bins** based on
   simple categories: small/medium/large (n_vertices), 1/2-3/4+ (n_chains),
   small/medium/large (surface_area).
2. Within each bin, randomly shuffle positives and negatives, then pair them
   up (first positive with first negative, second with second, etc.).
3. Assign pairs to splits as in nearest_neighbor.

**Why it works:** The bins force pairs to share rough structural categories
(size, chain count). This is simpler and more robust than computing distances
when metrics are noisy or incomplete.

**Limitation:** Pairs within a bin may still differ on finer-grained
variables (charge, concavity). Less precise than nearest_neighbor.

#### greedy

**How it works, step by step:**
1. Randomly shuffle the positive list and the negative list.
2. Take the first N positives and first N negatives to fill quotas.
3. If **replacement** is enabled (Section 13), new candidates arriving later
   can knock out already-selected ones if the swap reduces the BiasScore.

**Why use it:** It is the fastest strategy - no distance computation needed.
Works fine when the candidate pool is naturally well-balanced (all candidates
come from similar PDB queries).

**Limitation:** Without replacement, bias depends entirely on luck of the
random shuffle. With replacement enabled, it becomes a simple iterative
improvement algorithm.

---

## 11. Bias score and formulas

### 11.1 Standardized Mean Difference (SMD)

For a numeric variable $j$, the SMD between positives and negatives is:

$$
\text{SMD}_j =
\frac{\mu_{pos,j} - \mu_{neg,j}}
{\sqrt{(\sigma_{pos,j}^2 + \sigma_{neg,j}^2)/2}}
$$

Where:
- $\mu_{pos,j}$ is the mean of variable $j$ for positives
- $\mu_{neg,j}$ is the mean for negatives
- $\sigma^2$ are the variances

**Interpretation:**

| \|SMD\| | Status | Action |
|---|---|---|
| < 0.1 | Ideal | No action needed |
| 0.1 - 0.2 | Acceptable | Monitor |
| 0.2 - 0.5 | Concerning | Consider increasing candidate pool |
| >= 0.5 | Problematic | Strong bias signal; investigate |

The SMD is preferred over p-values because with enough data, even trivially
small differences become "statistically significant" without being practically
meaningful.

### 11.2 Composite BiasScore

The BiasScore aggregates SMDs across all balance variables, penalizing only
deviations above the acceptable threshold:

$$
\text{BiasScore} =
\sum_j w_j \cdot \max(0, |\text{SMD}_j| - \tau_j)^2
$$

Where:
- $w_j$ is the **weight** of variable $j$ (configured in `variable_weights`)
- $\tau_j$ is the **tolerance**: `smd_ideal` (0.1) for hard_balance,
  `smd_acceptable` (0.2) for soft_balance
- $\max(0, |\text{SMD}_j| - \tau_j)$ means only excess above threshold
  is penalized

The BiasScore is configured via:
```yaml
bias:
  max_bias_score: 1.0
  variable_weights:
    n_atoms: 2.0
    n_chains: 3.0
    n_vertices: 2.0
    surface_area: 2.0
    mean_concavity: 1.5
    # ... etc
```

### 11.3 Matching distance (nearest-neighbor mode)

$$
D(p,n) =
\sqrt{
\sum_j
\left(
\frac{x_{p,j} - x_{n,j}}{s_j}
\right)^2
}
$$

Where $s_j$ is the **interquartile range (IQR)** of variable $j$ - the
difference between the 75th and 25th percentiles. IQR is preferred over
standard deviation because it is not distorted by outliers. This robust
scaling prevents variables with large numeric ranges (like n_atoms, ranging
from hundreds to tens of thousands) from dominating variables with small
ranges (like shape_index, ranging from -1 to +1).

---

## 12. Split construction

### 12.1 Absolute sizes (recommended)

Specify exact sizes for each split:

```bash
python scripts/dataset/build_zinc_dataset.py --train-size 150 --val-size 100 --test-size 100
```

This produces:
- **train**: 75 positives + 75 negatives = 150 proteins
- **val**: 50 positives + 50 negatives = 100 proteins
- **test**: 50 positives + 50 negatives = 100 proteins

**Rules:**
- Every size must be **even** (50/50 balance per split).
- All three sizes must be provided.
- Sizes must be >= 0; at least one must be > 0.
- The builder will **not** silently produce smaller splits.

### 12.2 Insufficient candidates

If the candidate pool cannot fill the quotas:
1. The builder queries up to configured batch limits.
2. It screens up to `max_screened_candidates`.
3. If still insufficient:
   - **Default**: fails with a clear error message.
   - **With `--allow-smaller`**: produces the largest balanced set possible,
     distributed proportionally across splits.

### 12.3 Pair-based splitting

Matched positive/negative pairs are assigned to splits as **indivisible
units**. This preserves covariate matching within each split.

### 12.4 Sequence leakage prevention

The builder uses `sequence_hash` (SHA-1 of chain sequences) to prevent the
exact same protein sequence from appearing in different splits. Pairs sharing
a hash with an already-assigned pair are discarded.

For **homology-level** control (proteins with e.g. 40% sequence identity,
meaning they share 40% of amino acids in the same order - likely having
similar structures and functions), use **CD-HIT** or **MMseqs2** as a
separate step before building the dataset. These tools cluster proteins by
sequence similarity; you can then ensure that all members of a cluster go
to the same split, preventing near-duplicate structures from leaking
between train and test.

---

## 13. Replacement / greedy selection strategy

### 13.1 How selection works

1. **Initial fill**: candidates are assigned to splits up to quotas.
2. **BiasScore calculation**: current score is computed.
3. **Replacement evaluation**: when new candidates arrive, the builder checks
   if replacing an already-selected candidate reduces the BiasScore.
4. **Replacement criteria**:
   - Improvement must exceed `min_replacement_improvement` (default 0.01).
   - Total replacements limited by `max_replacements` (default 50).
   - Replacements respect quotas and sequence uniqueness.

### 13.2 Replacement history

All replacements are logged to `replacement_history.csv`:

| Column | Description |
|---|---|
| `type` | `positive` or `negative` |
| `removed` | Protein ID deselected |
| `added` | Protein ID selected instead |
| `bias_before` | BiasScore before replacement |
| `bias_after` | BiasScore after replacement |
| `improvement` | Reduction in BiasScore |

### 13.3 Greedy nature

The algorithm is **greedy** (locally optimal, not globally optimal). This is
sufficient in practice because the candidate pool is large and diverse.
Global optimization (simulated annealing) is reserved for future work.

---

## 14. Disk usage strategy

### 14.1 The problem

Full preprocessing of a single protein produces ~10-100 MB of files. For
10,000 candidates: potentially **hundreds of GB**.

### 14.2 The solution

The builder **never stores full preprocessing outputs** for unselected
candidates:

1. Each candidate gets an isolated temporary directory.
2. Heavy files are generated only if needed for metric extraction.
3. After extracting the lightweight profile (~1 KB), **all heavy files are
   deleted**.
4. The temporary directory is removed.

### 14.3 Policy flags

| Flag | Behavior |
|---|---|
| (default) | Delete everything after extraction |
| `--keep-temp` | Keep all temporary dirs (debug) |
| `--keep-temp-failures` | Keep only failed candidates' dirs |
| `max_tmp_gb` (config) | Pause workers if temp usage exceeds limit |

### 14.4 What survives

Only the **candidate profile** (~1 KB) is kept. Selected candidates are
written as protein ID lists. Actual heavy preprocessing runs later, only on
the final selected proteins, via `scripts/preprocess/preprocess_data.py`.

---

## 15. Parallel execution

### 15.1 Worker model

Each worker processes one candidate at a time in its own isolated temp
directory under `tmp_root/candidates/`.

### 15.2 Configuration

| Parameter | Default | Meaning |
|---|---|---|
| `--workers` | 4 | Number of parallel workers |
| `chunk_size` | 1 | Candidates per worker at once |

### 15.3 Practical guidance

- **Laptop / debugging**: 1-2 workers
- **Workstation**: 4-8 workers
- **Cluster node**: 16-32 workers

Do not blindly max out CPUs. MSMS, APBS, and disk I/O often bottleneck first.

### 15.4 Progress display

Progress bars (via `tqdm`) show: candidates processed, positives/negatives
accepted, current BiasScore.

---

## 16. Output files

### 16.1 Directory structure

```text
dataset_build_output/
|-- dataset_builder_report.md          # Comprehensive human-readable report
|-- dataset_builder_summary.json        # Machine-readable summary
|-- candidate_manifest.csv              # All candidates (accepted + rejected)
|-- candidate_manifest.jsonl            # JSONL version
|-- selected_manifest.csv               # Accepted candidates only
|-- rejected_manifest.csv               # Rejected with reasons
|-- replacement_history.csv             # Replacement log
|-- balance_before_matching.csv         # SMD table before selection
|-- balance_after_matching.csv          # SMD table after selection
|-- matching_pairs.csv                  # Positive/negative pair assignments
|-- dataset_build.log                   # Full run log
|-- dataset_build_status.json           # Run status (success/failed)
|-- figures/                            # Diagnostic plots
|   |-- balance_smd_before_after.png
|   |-- covariate_boxplots_by_label.png
|   |-- covariate_boxplots_by_split.png
|   |-- matching_distance_histogram.png
|   |-- bias_score_over_time.png
|   |-- candidate_rejection_reasons.png
|   |-- n_atoms_by_label.png
|   |-- n_chains_by_label.png
|   |-- mean_concavity_by_label.png
|   |-- mean_shape_index_by_label.png
|   `-- correlation_heatmap.png
`-- dataset/                            # FINAL PROTEIN LISTS
    |-- positives.txt
    |-- negatives.txt
    |-- all.txt
    |-- train.txt
    |-- val.txt
    |-- test.txt
    |-- train_positive.txt / train_negative.txt
    |-- val_positive.txt / val_negative.txt
    |-- test_positive.txt / test_negative.txt
    `-- summary.json
```

### 16.2 Key files

| File | Needed for training | Purpose |
|---|---|---|
| `dataset/train.txt` | **Yes** | Training proteins with explicit split and binary label |
| `dataset/val.txt` | **Yes** | Validation proteins with explicit split and binary label |
| `dataset/test.txt` | **Yes** | Test proteins with explicit split and binary label |
| `dataset/summary.json` | No | Split sizes and metadata |
| `dataset_builder_report.md` | No | Full audit report |
| `candidate_manifest.csv` | No | All metrics for all candidates |
| `balance_after_matching.csv` | No | SMD per variable |
| `figures/*.png` | No | Diagnostic plots |

The list files are intentionally explicit. Split files use:

```text
protein_id split binary_label
```

For example:

```text
1ABC_A train 1
2DEF_B train 0
```

Positive/negative helper lists may omit the split but still include the label:

```text
1ABC_A 1
2DEF_B 0
```

Training uses only this protein-level `binary_label`. Patch-level labels from
preprocessing are not used as training targets.

---

## 17. Reports and figures

### 17.1 dataset_builder_report.md

The main report is a comprehensive, **didactic** document. It is intended to be
read directly by a supervisor or reviewer without opening the CSV files first.
It now includes:

1. Executive summary
2. Configuration used
3. Requested vs obtained sizes
3. Candidate sources
4. How positive candidates were searched
5. How negative candidates were searched
6. Acceptance and rejection criteria
7. Most frequent rejection reasons
8. Metric glossary
9. Matching variables
10. Audit-only variables
11. SMD, BiasScore and matching-distance explanations
12. BiasScore contribution table
13. Matching-distance distribution
14. Balance tables before and after matching
15. Final split construction
16. Leakage control
17. Embedded figure references
18. Automatic recommendations
19. Generated file listing

The report is designed to be understandable without prior knowledge of the
codebase.

All automatically generated Markdown tables are written through a central table
renderer. This escapes `|`, backslashes and newlines inside cells, so rejection
reasons such as `metal|zinc annotation` do not break the table layout.

A sibling file called `dataset_builder_report.md.validation.txt` is also written.
It contains either `OK` or warnings about broken table structure, missing figure
references or table-of-contents links that do not point to a real section.

### 17.2 Metric explanations in the report

The report separates metrics by role:

- **Pre-label metrics** exist before Zn labels are constructed. These are valid
  for matching and bias detection. Examples: `n_atoms`, `n_residues`,
  `n_chains`, `n_vertices`, `surface_area`, `mesh_density`,
  `mean_shape_index`, `mean_ddc`, `mean_concavity`, `mean_charge`.
- **Label-derived metrics** depend on Zn labels or the presence of accepted Zn
  sites. They are useful for auditing the final dataset, but must not be used to
  select negatives. Examples: `n_valid_zn_sites`,
  `n_positive_vertices_hard`, `positive_patch_fraction`, `mean_soft_label`.

In PDB-only query mode, the builder can collect candidate IDs and basic metadata
but it does not know surface labels, patch labels or final soft-label values.
The report therefore marks metrics such as `positive_patch_fraction` as **not
available in PDB-only mode**. To use those metrics, run full preprocessing on
the candidate lists, then rerun the builder with the resulting
`dataset_summary.csv`.

The report explains the main bias statistics with input data, formula and
interpretation.

Standardized Mean Difference:

$$
SMD_j =
\frac{\mu_{pos,j} - \mu_{neg,j}}
{\sqrt{(\sigma_{pos,j}^2 + \sigma_{neg,j}^2)/2}}
$$

Composite BiasScore:

$$
BiasScore = \sum_j w_j \max(0, |SMD_j| - \tau_j)^2
$$

Nearest-neighbor matching distance:

$$
D(p,n) =
\sqrt{
\sum_j
\left(
\frac{x_{p,j} - x_{n,j}}{s_j}
\right)^2
}
$$

Interpretation:

- `|SMD| < 0.1`: ideal balance.
- `0.1 <= |SMD| < 0.2`: usually acceptable.
- `0.2 <= |SMD| < 0.5`: review.
- `|SMD| >= 0.5`: strong difference.

### 17.3 Figures

| Figure | What it shows |
|---|---|
| `balance_smd_before_after.png` | SMD bar chart before/after matching |
| `covariate_boxplots_by_label.png` | Box plots: positives vs negatives |
| `covariate_boxplots_by_split.png` | Box plots: train vs val vs test |
| `matching_distance_histogram.png` | Distribution of matching distances |
| `bias_score_over_time.png` | BiasScore evolution |
| `candidate_rejection_reasons.png` | Rejection reason frequencies |
| `n_atoms_by_label.png` | Atom count distributions |
| `n_chains_by_label.png` | Chain count distributions |
| `mean_concavity_by_label.png` | Concavity distributions |
| `mean_shape_index_by_label.png` | Shape index distributions |
| `correlation_heatmap.png` | Pre-label variable correlations |

---

## 18. How to run

### 18.1 Minimal example

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 150 --val-size 100 --test-size 100 --workers 8
```

### 18.2 Full example with RCSB queries

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 200 --val-size 100 --test-size 100 --query-rcsb --max-pos-batches 10 --max-neg-batches 10 --workers 16 --resume --continue-on-error
```

### 18.3 Using existing dataset summary

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --dataset-summary outputs/preprocess/dataset_summary.csv --train-size 150 --val-size 50 --test-size 50 --workers 4
```

### 18.4 CLI reference

```
--config PATH              YAML configuration file
--output-dir DIR           Override output directory
--train-size N             Total proteins in train (must be even)
--val-size N               Total proteins in validation (must be even)
--test-size N              Total proteins in test (must be even)
--allow-smaller            Accept smaller dataset if quotas cannot be met
--query-rcsb               Query RCSB Search API
--max-pos-batches N        Max RCSB batches for positives
--max-neg-batches N        Max RCSB batches for negatives
--dataset-summary PATH     Path to existing dataset_summary.csv
--positive-candidates PATH Path to positive candidate list
--negative-candidates PATH Path to negative candidate list
--surface-backend {masif,none}
--quality-profile {strict,balanced,relaxed}
--selection-mode {greedy,matched_pairs,nearest_neighbor}
--no-negative-text-filter  Disable text-based negative filtering
--no-replacement           Disable candidate replacement
--max-bias-score F         Maximum acceptable BiasScore
--workers N                Number of parallel workers
--resume                   Resume interrupted run
--continue-on-error        Continue on individual candidate failure
--max-screened N           Max candidates to screen
--seed N                   Random seed
```

---

## 19. How to interpret the output

### 19.1 First check

Open `dataset_build_status.json`. If `status` is `success`, proceed.
If `failed`, inspect `dataset_build.log`.

### 19.2 Check split sizes

Open `dataset/summary.json` and verify each split has equal positives and
negatives, and that totals match your requested sizes.

### 19.3 Check bias

In `dataset_builder_report.md`:
- **BiasScore**: should be below `max_bias_score` (default 1.0).
- **Worst variable**: the one with highest |SMD|.
- **Status counts**: how many variables are ideal/acceptable/concerning/problematic.

### 19.4 Check figures

`figures/balance_smd_before_after.png`: orange bars (after matching) should
be substantially lower than blue bars (before) for hard_balance variables.

### 19.5 Check rejections

`figures/candidate_rejection_reasons.png` shows why candidates were rejected.
Adjust filters if too many good candidates are being lost.

---

## 20. How to run final preprocessing afterwards

After the builder produces `train.txt`, `val.txt`, `test.txt`, run:

```bash
python scripts/preprocess/preprocess_data.py --protein-list outputs/dataset_build/zinc_v1/dataset/train.txt outputs/dataset_build/zinc_v1/dataset/val.txt outputs/dataset_build/zinc_v1/dataset/test.txt --config configs/preprocess/default.yaml --num-workers 32 --resume --continue-on-error
```

This generates full molecular surfaces, per-vertex features, Zn labels,
surface patches, and audit reports for the selected proteins only.

See `docs/preprocessing.md` for detailed preprocessing documentation.

---

## 21. Limitations

### 21.1 Sequence homology

The builder uses **exact** sequence hashes, not homology clustering. Proteins
with high sequence similarity may leak between splits. Use CD-HIT or MMseqs2
for stricter control.

### 21.2 Greedy selection

The replacement algorithm is greedy, not globally optimal. For very small
candidate pools, detectable bias may remain.

### 21.3 Surface backend

With `surface_backend: none`, shape and concavity metrics are unavailable,
limiting bias control to PDB-level metrics (size, chain count).

### 21.4 Negative label uncertainty

A "clean" negative may still bind Zn under conditions not captured in its
PDB record. This is inherent to structure-based negative sets.

### 21.5 Chemical space coverage

The dataset may not cover the full diversity of Zn-binding sites. Unusual
coordination geometries or non-canonical Zn-binding residues may be
underrepresented.

---

## 22. Troubleshooting

### "Not enough matched pairs"

Increase `max_positive_query_batches` / `max_negative_query_batches`, relax
`quality_profile`, or switch to `surface_backend: none` if surface metrics
are unavailable.

### "All Zn query variants failed"

Check internet access and that `requests` is installed (`pip install requests`).
RCSB API may be temporarily unavailable - retry with `--resume`.

### "BiasScore exceeds maximum"

Expand candidate pool, adjust variable weights, relax SMD thresholds, or
switch to `nearest_neighbor` mode.

### "MSMS/APBS tool not found"

Set `surface_backend: none` or install the required external tools. See
`installation/README.md`.

### "Output directory not empty"

Use `--resume` to skip already-processed candidates.

### Checking the log

`dataset_build_output/dataset_build.log` records all messages. Inspect it
first when something goes wrong.

---

## See Also

- `docs/preprocessing.md` - Full preprocessing pipeline documentation.
- `configs/dataset/zinc_dataset.yaml` - Annotated configuration reference.
- `configs/preprocess/default.yaml` - Preprocessing configuration reference.

---

*Documentation version: nnaf-dataset-builder-v1. Last updated: 2026-05-29.*
