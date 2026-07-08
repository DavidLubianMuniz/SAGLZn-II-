# NNAF Zn Preprocessing Methodology

> **Note:** This document describes **Phase 2** of the NNAF Zn workflow:
> full preprocessing of already-selected proteins.
>
> **Phase 1** (selecting which proteins to use) is handled by the dataset
> builder. See **[docs/dataset_builder.md](dataset_builder.md)** for the
> official dataset construction documentation.
>
> The recommended workflow is:
> 1. Run `build_zinc_dataset.py` to produce `train.txt`, `val.txt`, `test.txt`.
> 2. Run `preprocess_data.py` on those lists (this document).

---

## Table of Contents

- [1. Purpose of this document](#1-purpose-of-this-document)
- [2. What problem are we solving?](#2-what-problem-are-we-solving)
- [3. Why is labelling difficult?](#3-why-is-labelling-difficult)
- [4. Protein identifiers and PDB records](#4-protein-identifiers-and-pdb-records)
- [5. Surface construction](#5-surface-construction)
- [6. Per-vertex features](#6-per-vertex-features)
- [6.1 Optional Zn surface features v2](#61-optional-zn-surface-features-v2)
  - [Strict Lewis features](#strict-lewis-features)
  - [AAindex projection](#aaindex-projection)
  - [C-alpha compactness and CHED constellations](#c-alpha-compactness-and-ched-constellations)
  - [Running the feature module directly](#running-the-feature-module-directly)
  - [Running inside preprocessing](#running-inside-preprocessing)
  - [Why the PLY viewer shows many fields](#why-the-ply-viewer-shows-many-fields)
  - [Which v2 channels should be used first?](#which-v2-channels-should-be-used-first)
  - [Recommended ablations](#recommended-ablations)
- [7. Detecting candidate Zn atoms](#7-detecting-candidate-zn-atoms)
- [8. What does "coordination" mean?](#8-what-does-coordination-mean)
- [9. Zn acceptance and rejection criteria](#9-zn-acceptance-and-rejection-criteria)
- [10. Projecting Zn sites to the surface](#10-projecting-zn-sites-to-the-surface)
  - [What does "nearest surface vertex" mean?](#what-does-nearest-surface-vertex-mean)
  - [Who decides whether the projection is close enough?](#who-decides-whether-the-projection-is-close-enough)
- [11. Surface distance](#11-surface-distance)
  - [Euclidean distance](#euclidean-distance)
  - [Surface or geodesic distance](#surface-or-geodesic-distance)
- [12. Hard vertex label](#12-hard-vertex-label)
- [13. Ignore mask](#13-ignore-mask)
- [14. Soft vertex label](#14-soft-vertex-label)
- [15. Patch labels](#15-patch-labels)
- [15.1 What does a patch prediction mean?](#151-what-does-a-patch-prediction-mean)
- [16. MaSIF-style patches](#16-masif-style-patches)
- [17. Patch vertex selection modes](#17-patch-vertex-selection-modes)
  - [17.1 `nearest`](#171-nearest)
  - [17.2 `random`](#172-random)
  - [17.3 `all`](#173-all)
- [18. Audit metrics](#18-audit-metrics)
- [19. Bias metrics](#19-bias-metrics)
- [19.1 Dataset-level summaries and diagnostic plots](#191-dataset-level-summaries-and-diagnostic-plots)
- [20. Approximate cavity metrics](#20-approximate-cavity-metrics)
- [21. Output format](#21-output-format)
  - [21.1 Global files](#211-global-files)
  - [21.2 Per-protein metadata](#212-per-protein-metadata)
  - [21.3 `surface/`](#213-surface)
  - [21.4 `features/`](#214-features)
  - [21.5 `zinc/`](#215-zinc)
  - [21.6 `patches/`](#216-patches)
- [22. Running the pipeline](#22-running-the-pipeline)
- [23. Validation](#23-validation)
- [24. Current limitations and TODOs](#24-current-limitations-and-todos)
- [25. Practical interpretation](#25-practical-interpretation)

---

## 1. Purpose of this document

This document explains the preprocessing pipeline used in **NNAF** for Zn-binding
surface learning tasks. It is written for readers with a computer science
background. Some chemistry concepts are necessary, but they are introduced
gradually and without assuming previous specialist knowledge.

The preprocessing pipeline converts a protein structure into a set of files that
can be consumed later by datasets, models, evaluation scripts, and visualizers.
For each protein, it produces:

- a molecular surface mesh;
- per-vertex features;
- Zn-binding site metadata;
- hard, soft, and ignore labels on surface vertices;
- MaSIF-style surface patches;
- patch-level labels;
- validation reports;
- dataset audit statistics for detecting possible biases.

The main entry point is:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --config NNAF/configs/preprocess/default.yaml
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

`NNAF/configs/preprocess/default.yaml` is intentionally commented and can be
used as a quick reference for the meaning, default value, risks, and typical
alternatives of each preprocessing parameter. Its values are conservative
starting points. They should be checked visually on PLY outputs and statistically
through the dataset audit reports before being treated as final experimental
settings.

The most relevant implementation files are:

- `src/preprocess/pipeline.py`: high-level orchestration.
- `src/preprocess/config.py`: preprocessing configuration.
- `src/preprocess/precompute.py`: creation of model-ready precomputed files.
- `src/preprocess/io/pdb_io.py`: PDB parsing and protein list handling.
- `src/preprocess/io/pdb_download.py`: legacy MaSIF PDB download/protonation step.
- `src/preprocess/io/writer.py`: stable output writing.
- `src/preprocess/surface/pdb_extract_and_triangulate.py`: chain extraction, MSMS surface generation, APBS/MaSIF features, and PLY writing.
- `src/preprocess/surface/surface.py`: PLY reading and feature array extraction.
- `src/preprocess/surface/mesh_utils.py`: mesh graph, distances, normals, and concavity utilities.
- `src/preprocess/labels/zinc_sites.py`: Zn detection and site filtering.
- `src/preprocess/labels/labels.py`: hard, soft, and ignore vertex label construction.
- `src/preprocess/patches/patches.py`: configurable patch construction and patch labels.
- `src/preprocess/audit/metrics.py`: protein-level and dataset-level audit metrics.
- `src/preprocess/audit/validation.py`: automatic validation after preprocessing.

---

## 2. What problem are we solving?

The final machine learning problem is to detect regions of a protein surface that
are associated with Zn-binding.

A protein is a chain, or several chains, of amino acids. Each amino acid is made
of atoms. A Zn ion does not usually bind to an entire amino acid as a single
object. Instead, it is coordinated by several atoms, often from several nearby
amino acids.

A simplified picture is:

```text
protein residues  ->  atoms that can coordinate Zn  ->  Zn-binding site
```

For example, a Zn site may involve atoms from multiple residues such as
histidine, cysteine, aspartate, or glutamate. In the code and documentation,
these are sometimes abbreviated as **CHED**:

- `CYS`: cysteine;
- `HIS`: histidine;
- `ASP`: aspartate;
- `GLU`: glutamate.

These residues are preferred because they often contain atoms capable of
interacting with metal ions such as Zn. In simple terms, Zn is positively charged,
and it tends to be stabilized by nearby atoms that can donate electron density,
commonly nitrogen (`N`), oxygen (`O`), or sulfur (`S`) atoms.

This matters because the model does **not** operate directly on amino acids or
atoms. It operates on a **surface mesh**.

---

## 3. Why is labelling difficult-

The PDB file gives atomic coordinates. The model, however, sees a triangulated
surface. A surface mesh is made of:

- vertices: points on the molecular surface;
- faces: triangles connecting vertices;
- features: numeric values attached to each vertex.

There is no exact one-to-one correspondence:

```text
one amino acid != one surface vertex
one Zn site    != one surface vertex
```

A single residue can be represented by several surface vertices. A Zn-binding
site can involve several residues. Therefore, a Zn site should usually correspond
to a **small region of the surface**, not a single vertex.

A useful mental model is:

```text
atomic Zn site
     |
     v
nearby coordinating atoms
     |
     v
projected positions on the surface mesh
     |
     v
nearby surface vertices marked as positive or uncertain
```

The main difficulty is deciding which surface vertices should be labelled as
positive. A vertex very close to the projected site should be a clear positive.
A far away vertex should be negative. Vertices around the boundary are uncertain.

For this reason, NNAF stores three kinds of labels:

1. **hard label**: a strict binary label;
2. **soft label**: a continuous confidence-like label;
3. **ignore mask**: a mask for ambiguous vertices.

---

## 4. Protein identifiers and PDB records

Proteins are identified by strings such as `1ABC_A`, where:

- `1ABC` is the PDB identifier;
- `A` is the selected chain.

If no chain is supplied, the MaSIF triangulation step uses all protein chains
found in the structure.

The pipeline reads fixed-width PDB records:

- `ATOM`: standard protein atoms;
- `HETATM`: non-standard atoms or molecules, including metal ions such as Zn.

Alternate atom locations other than blank or `A` are ignored. Hydrogen atoms are
ignored when collecting protein heavy atoms. In this document, a **heavy atom**
means any non-hydrogen atom.

---

## 5. Surface construction

The default surface backend is `masif`. It keeps the MaSIF preprocessing logic
vendored under `src/preprocess/masif/`.

The real molecular surface pipeline performs:

1. chain extraction;
2. solvent-excluded surface generation using MSMS;
3. mesh regularization using PyMeshLab;
4. assignment of MaSIF-style features;
5. PLY writing.

The external tools required for real surfaces include MSMS, APBS, pdb2pqr,
multivalue, and a reduce-compatible protonation tool. If these tools are missing,
the pipeline must raise a clear error.

The option `surface.backend: synthetic` exists only for smoke checks and CI. It
does not generate a biologically meaningful molecular surface.

---

## 6. Per-vertex features

The stable per-vertex feature matrix is:

```text
[shape_index, ddc, hbond, charge, hphob]
```

These values are stored in:

```text
features/feature_matrix.npy
features/feature_names.json
```

The meaning of the features is:

| Feature | Intuition |
|---|---|
| `shape_index` | Local surface shape: whether the region looks more like a bump, saddle, or cavity. |
| `ddc` | A geometry-related proxy derived from distance-dependent curvature. |
| `hbond` | Tendency of the local region to participate in hydrogen bonding. |
| `charge` | Electrostatic potential or charge-related value. |
| `hphob` | Hydrophobicity, roughly how water-avoiding the local region is. |

Future model code should read the feature names instead of assuming a hidden
column order.

---

## 6.1 Optional Zn surface features v2

`modern_masif` also provides an optional, modular second version of Zn-oriented
surface features. The implementation lives in:

- `src/core/features/zn_surface_features_v2.py`
- `src/core/features/aaindex_surface_projection.py`
- compatibility CLI: `python -m preprocessing.features.zn_surface_features_v2`

These features are designed as protein-derived descriptors, not labels. They do
not use:

- real Zn coordinates;
- distances to Zn;
- known coordinating-residue labels;
- external Zn-site predictors;
- `HETATM`, metals, ligands, waters or cofactors as inputs.

Only protein `ATOM` records and the already generated surface vertices are used.
This avoids leaking the ground truth into the model.

### Strict Lewis features

The old `zn_lewis_donor` channel was intentionally broad and can behave like a
generic polar-density map. The v2 strict Lewis group uses only the side-chain
atoms most commonly associated with Zn coordination:

| Residue atom | Type | Weight |
|---|---:|---:|
| `CYS SG` | S | 1.00 |
| `HIS ND1` / `HIS NE2` | N | 0.90 |
| `ASP OD1` / `ASP OD2` | O | 0.65 |
| `GLU OE1` / `GLU OE2` | O | 0.65 |

Backbone `O`, backbone `N`, `SER`, `THR`, `TYR`, `ASN`, `GLN`, `MET`, and
generic polar atoms are not counted in the strict numerator.

For a vertex \(v\), candidate atoms are grouped by residue and only the maximum
contribution within each residue is used:

$$
score(v) =
\log\left(1 +
\sum_r \max_{a \in r}
w(a)\exp\left(-\frac{\|v-a\|^2}{2\sigma^2}\right)
\right)
$$

This prevents an aspartate or glutamate with two oxygens from counting as two
independent ligands. Default parameters are `sigma = 1.5 A` and
`cutoff = 4.5 A`.

The strict Lewis group writes:

- `zn_lewis_strict`;
- `zn_N_density`;
- `zn_O_density`;
- `zn_S_density`;
- `zn_ched_density`;
- `zn_specificity_ratio`.

`zn_specificity_ratio` divides the strict CHED density by a broader N/O/S polar
density. It is meant to distinguish a specifically Zn-compatible region from a
region that is merely polar.

### AAindex projection

The v2 module can project AAindex1 residue scales to the surface with a
representative-atom mapping. By default, each residue value is anchored at its
C-alpha atom and interpolated to vertices by a Gaussian kernel:

$$
AAIndex_i(v) =
\frac{
\sum_r value_i(r)\exp\left(-\frac{\|v-CA_r\|^2}{2\sigma_{aa}^2}\right)
}{
\sum_r \exp\left(-\frac{\|v-CA_r\|^2}{2\sigma_{aa}^2}\right)
}
$$

The default AAindex accessions are:

- `CHAM820101`: polarizability;
- `CHAM830107`: charge transfer capability;
- `CHAM830108`: charge transfer donor capability;
- `ZIMJ680103`: Zimmerman polarity index.

AAindex values are normalized across the 20 amino acids before projection
(`zscore_20aa` by default). The module can read either an AAindex1 flat-file or a
pre-extracted JSON/YAML file of accession-to-amino-acid values.

### C-alpha compactness and CHED constellations

Zn sites often involve several residues close in 3D space. The v2 module
therefore computes C-alpha compactness descriptors before projecting them to the
surface. For each C-alpha, neighbors are selected within `radius_ca` (`6 A` by
default); the feature then uses the mean distance to the closest `k_ca`
neighbors inside that radius:

$$
compactness(r) =
\exp\left(-\frac{mean\_knn\_CA\_distance(r)}{\tau_{ca}}\right)
$$

For CHED residues, the same radius-limited idea is applied only to Cys, His,
Asp, and Glu C-alpha atoms. It also counts nearby CHED C-alpha atoms within
`radius_ca`. The most selective channel is:

$$
ched\_constellation\_score(v) =
projected\_ched\_density(v)
\cdot projected\_ched\_compactness(v)
\cdot \min\left(1, \frac{projected\_ched\_neighbor\_count(v)}{3}\right)
$$

This channel is intended to down-weight isolated histidines or isolated acidic
residues that would otherwise produce broad false-positive stains.

The C-alpha group writes:

- `ca_local_compactness`;
- `ched_ca_compactness`;
- `ched_constellation_score`.

### Running the feature module directly

Direct feature computation is useful for debugging a mesh/PDB pair:

```bash
python -m preprocessing.features.zn_surface_features_v2 --mesh path/to/mesh.ply --pdb path/to/protein.pdb --out path/to/zn_surface_features_v2.npz --aaindex path/to/aaindex1 --sigma-lewis 1.5 --cutoff-lewis 4.5 --sigma-aa 4.0 --cutoff-aa 12.0 --sigma-ca 4.0 --cutoff-ca 12.0
```

If no AAindex file is supplied, AAindex channels are disabled in the direct CLI
unless `--enable-aaindex` is used. If `--enable-aaindex` is used without an
AAindex source, the command fails with a clear error.

### Running inside preprocessing

Use the existing precompute entry point and enable the v2 channels:

```bash
python scripts/Precompute/precomputeProtein.py -p 1ABC_A --output-root data/data_preparation/zn_v2_debug --zn --zn-surface-features-v2 --zn-v2-aaindex-path path/to/aaindex1 --compute-stats data/datasets/Zn/train.txt
```

The preprocessing output then contains:

- `precompute/_input_feat.npy`, with the v2 channels appended after the MaSIF
  base channels;
- `precompute/_input_feat_names.npy`, with the exact channel order.

There is no separate training tensor for the v2 channels. The data loader reads
`_input_feat.npy` only and uses `_input_feat_names.npy` to select columns by
name. The standalone v2 CLI can still write an `.npz` for debugging, but normal
precompute outputs keep model inputs in the single `_input_feat.npy` file.

### Why the PLY viewer shows many fields

The PLY viewer lists every scalar property stored on each surface vertex. That
list is not the same thing as the feature set used by a model. A typical Zn v2
PLY may contain:

- MaSIF base input properties, such as `charge`, `hbond`, and `hphob`;
- Zn labels, such as `zn_label` or `zn_labels`, used for visualization and
  evaluation, not as input features;
- strict Zn v2 diagnostic/input channels;
- AAindex channels only if an AAindex source was supplied during preprocessing.

Training code chooses features from `_input_feat_names.npy` through the
experiment config. Do not use `zn_label` or `zn_labels` as input features; they
are ground truth.

The v2 channels are intentionally decomposed into several interpretable maps.
This is useful for ablations and debugging: for example, a broad oxygen density
map can be separated from a more selective CHED constellation map.

| PLY field | Source | Use as model input? | Meaning |
|---|---|---|---|
| `charge` | MaSIF/APBS | Yes, baseline | Electrostatic potential projected to the surface. |
| `hbond` | MaSIF | Yes, baseline | Local hydrogen-bond propensity. |
| `hphob` | MaSIF | Yes, baseline | Hydrophobicity/hydropathy. |
| `zn_label`, `zn_labels` | Zn ground truth | No | Vertex or patch label used for visualization/evaluation. Never train on this as an input feature. |
| `zn_lewis_strict` | Zn v2 strict Lewis | Recommended first v2 feature | Compact CHED-only Zn-compatible donor score. |
| `zn_N_density` | Zn v2 strict Lewis | Ablation/debug | His ND1/NE2 nitrogen contribution. |
| `zn_O_density` | Zn v2 strict Lewis | Ablation/debug | Asp/Glu carboxylate oxygen contribution. Can be broader than the final site. |
| `zn_S_density` | Zn v2 strict Lewis | Ablation/debug | Cys SG sulfur contribution. Often sparse and informative. |
| `zn_ched_density` | Zn v2 strict Lewis | Usually redundant with `zn_lewis_strict` | Raw/log CHED density before specificity comparison. |
| `zn_specificity_ratio` | Zn v2 strict Lewis | Experimental | CHED density divided by broad N/O/S polar density. Helps distinguish Zn-like chemistry from generic polarity. |
| `ca_local_compactness` | Zn v2 C-alpha | Control/experimental | General local compactness of residues, not Zn-specific. Can introduce global structure bias. |
| `ched_ca_compactness` | Zn v2 C-alpha | Recommended ablation | Compactness restricted to CHED residues. |
| `ched_constellation_score` | Zn v2 C-alpha | Recommended first v2 feature | High when several CHED residues form a compact local constellation. Designed to reduce isolated-His stains. |
| `aaidx_CHAM820101_polarizability` | AAindex | Use only if AAindex was enabled | Residue polarizability projected from C-alpha. |
| `aaidx_CHAM830107_charge_transfer` | AAindex | Use only if AAindex was enabled | Charge-transfer capability projected from C-alpha. |
| `aaidx_CHAM830108_charge_transfer_donor` | AAindex | Use only if AAindex was enabled | Charge-transfer donor capability projected from C-alpha. |
| `aaidx_ZIMJ680103_polarity` | AAindex | Use only if AAindex was enabled | Zimmerman polarity scale projected from C-alpha. |

If `--zn-surface-features-v2` is used without `--zn-v2-aaindex-path` or
`--zn-v2-aaindex-values-path`, new preprocessing runs do not write AAindex
channels. Older runs generated zero-valued AAindex placeholders; if you see
AAindex fields in a run created without an AAindex source, regenerate that root
with `--force` to remove the placeholders.

### Which v2 channels should be used first?

Recommended order:

1. `masif_base`: baseline with the original five MaSIF channels.
2. `base_plus_zn_v2_strict`: adds only `zn_lewis_strict`.
3. `base_plus_zn_v2_ca`: adds `ched_ca_compactness` and
   `ched_constellation_score`.
4. `base_plus_zn_v2_nos`: tests whether separated N/O/S maps add useful signal.
5. `base_plus_zn_v2_aaindex`: only if AAindex was actually provided.
6. `base_plus_zn_v2_all`: final ablation only after the smaller groups are
   checked.

For localization, the most interpretable first pair is usually
`zn_lewis_strict` plus `ched_constellation_score`. Avoid starting with
`base_plus_zn_v2_all`: it can make it harder to know whether performance comes
from a chemically meaningful signal or from broad correlated descriptors.

Feature selection can be fully manual in experiment YAMLs. For example, base
MaSIF plus only strict Lewis:

```yaml
features:
  mode: all
  group: masif_base
  include: [zn_lewis_strict]
```

Base MaSIF plus only the CHED constellation score:

```yaml
features:
  mode: all
  group: masif_base
  include: [ched_constellation_score]
```

Only one feature, without the MaSIF base channels:

```yaml
features:
  mode: only
  features: [ched_constellation_score]
```

The example suite `scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml`
contains ready-to-edit ablations for these cases.

### Normalization of new channels

The recommended training setup is:

1. compute v2 features with `--zn-v2-normalization none`;
2. run precompute with `--compute-stats data/datasets/Zn/train.txt`;
3. train with the resulting `normalization_stats.json`.

The stats file is computed from training proteins only. It reads the actual
last dimension of `_input_feat.npy`, uses `_input_feat_names.npy` as
`feature_order`, and therefore includes any v2 channels that were appended to
the tensor. Validation and test must reuse the same train stats.

The only exception is AAindex scale normalization: AAindex values are normalized
across the 20 amino acids before projection (`zscore_20aa` by default). This is
not dataset leakage; it uses the fixed residue scale, not train/validation/test
data. The projected AAindex channels are still included in the train-only
`normalization_stats.json` when present.

### Recommended ablations

The following feature groups are available in experiment configs:

| Feature group | Meaning |
|---|---|
| `masif_base` | Original MaSIF channels only. |
| `base_plus_zn_v2_strict` | MaSIF plus `zn_lewis_strict`. |
| `base_plus_zn_v2_nos` | MaSIF plus separated strict N/O/S densities. |
| `base_plus_zn_v2_aaindex` | MaSIF plus AAindex projected channels. |
| `base_plus_zn_v2_ca` | MaSIF plus CHED compactness/constellation channels. |
| `base_plus_zn_v2_all` | MaSIF plus all v2 channels. |

More features are not automatically better. The intended workflow is to compare
each group against the MaSIF baseline and inspect whether the feature is
localized. A diagnostic warning sign is a channel whose high values cover more
than about 30-40 percent of the surface.

---

## 7. Detecting candidate Zn atoms

A Zn candidate is a `HETATM` record satisfying at least one of:

- residue name is `ZN`;
- element is `ZN`;
- atom name is `ZN`.

Not every Zn in a PDB file should automatically become a positive training
signal. Some Zn atoms may be poorly resolved, weakly connected to the selected
protein chain, coordinated mainly by non-protein molecules, or otherwise not
useful for this task.

Therefore, candidate Zn atoms are filtered before creating surface labels.

Every candidate, accepted or rejected, is written to:

```text
zinc/zinc_sites.json
```

This is important because it allows later auditing. A rejected site should have a
clear rejection reason.

---

## 8. What does "coordination" mean?

A Zn ion is considered coordinated when it has nearby atoms that can stabilize
it. In this preprocessing, a **coordinating atom** is a protein heavy atom close
to the Zn, usually within `zinc.coordination_distance`.

By default, the pipeline pays special attention to atoms with elements:

```text
N, O, S
```

because nitrogen, oxygen, and sulfur atoms commonly participate in metal-binding
environments.

The pipeline also records whether the coordinating residues belong to the CHED
set:

```text
CYS, HIS, ASP, GLU
```

These residues are not automatically the only possible Zn ligands, but they are
biologically plausible and useful for auditing.

A simple example:

```text
Zn atom
  |
  |-- nearby N atom from HIS
  |-- nearby S atom from CYS
  |-- nearby O atom from ASP
```

In this case, the Zn candidate is more likely to correspond to a real protein
coordination site than a Zn atom floating near the surface with very few protein
contacts.

---

## 9. Zn acceptance and rejection criteria

The configurable criteria are defined in the `zinc` section of the YAML config:

- `min_occupancy`;
- `missing_occupancy_policy`;
- `nearby_protein_distance`;
- `coordination_distance`;
- `min_coordinating_residues`;
- `min_coordinating_atoms`;
- `donor_elements`;
- `preferred_residues`;
- `require_donor_atom`;
- `chain_policy`;
- `reject_interchain_sites`;
- `site_confidence_min`.

Conceptually, the pipeline asks:

1. Is this atom really Zn-
2. Is the occupancy acceptable-
3. Is it close to the selected protein chain-
4. Are there enough nearby protein atoms-
5. Are there enough nearby plausible donor atoms-
6. Are there enough nearby residues-
7. Does it violate the configured chain policy-
8. Is the site confidence high enough-

The confidence score is not meant to be a crystallographic truth score. It is a
transparent heuristic used for metadata and, optionally, for scaling soft labels.

A useful way to think about it is:

```text
site_confidence = how much evidence this candidate Zn has of being a real protein-associated site
```

---

## 10. Projecting Zn sites to the surface

The Zn site is defined in atomic coordinates, but the model works on the surface
mesh. Therefore, the site must be mapped to surface vertices.

The main projection used for labels is **not** the Zn ion itself. The pipeline
primarily projects the **coordinating atoms**: the protein atoms that are close to
and chemically plausible for stabilizing the Zn. These atoms are part of the
protein surface or close to it, so they usually provide a more meaningful link
between the atomic site and the surface mesh than the metal coordinate alone.

For each accepted Zn site:

1. find its coordinating atoms;
2. for each coordinating atom, find the nearest surface vertex;
3. keep that vertex as a projected seed if the projection is acceptable;
4. collect all accepted projected vertices into a seed set.

This seed set is denoted:

$$
S_{\mathrm{site}}
$$

where each element of $S_{\mathrm{site}}$ is a surface vertex associated with one
coordinating atom.

A simplified diagram:

```text
coordinating atom 1  ---> nearest surface vertex s1
coordinating atom 2  ---> nearest surface vertex s2
coordinating atom 3  ---> nearest surface vertex s3

S_site = {s1, s2, s3}
```

The Zn coordinate can still be used as an auxiliary distance component, for
example to store `distance_to_nearest_zn.npy` or `score_Zn`. However, the default
surface seeds should come from coordinating atoms rather than from the Zn ion
alone.

### What does "nearest surface vertex" mean?

For an atom with coordinate $a$ and a surface mesh with vertices $V$, the nearest
surface vertex is:

$$
s(a) = \arg\min_{v \in V} \|v-a\|_2
$$

This is a nearest-neighbour query in 3D Euclidean space. The projection does not
require the atom to land exactly on a vertex. It almost never will. Instead, the
closest available mesh vertex is used as the discrete surface representative of
that atom.

### Who decides whether the projection is close enough-

There are two different distances that should not be confused:

1. **Projection distance**: distance from a coordinating atom to its nearest
   surface vertex.
2. **Label radius**: distance from a projected seed to nearby surface vertices
   when creating hard, soft, and ignore labels.

The projection distance is a quality-control value. If a coordinating atom is too
far from the surface, its projected seed may be unreliable. This can be checked
with a configurable threshold such as:

```yaml
labels:
  max_seed_projection_distance: 2.0
```

or an equivalent field. If the distance is larger than this threshold, the seed
should be rejected or at least flagged in `zinc_sites.json`.

The label radius is different. Once a seed is accepted, `labels.hard_radius` and
`labels.ignore_radius` decide how far around that seed the surface is marked as
positive or ambiguous.

The projection distances and seed vertex identifiers are stored in
`zinc_sites.json` so this decision can be audited later.

---

## 11. Surface distance

When deciding whether a vertex is close to a Zn site, there are two possible
types of distance:

### Euclidean distance

This is the straight-line 3D distance:

$$
d_{\mathrm{euclidean}}(a,b) = \|a-b\|_2
$$

It is fast and simple. However, it can be misleading in pockets or cavities,
because two points may be close in 3D but separated by the surface geometry.

### Surface or geodesic distance

This is the distance along the mesh surface. It better respects the molecular
surface.

For labels and patches, geodesic distance is preferred when available. Euclidean
distance is only a documented fallback.

---

## 12. Hard vertex label

The hard label is the strict binary label. It marks vertices that are clear
positives.

For a surface vertex $v$:

$$
y_{\mathrm{hard}}(v) =
\mathbf{1}\left[
d_{\mathrm{surface}}(v, S_{\mathrm{site}}) \le r_{\mathrm{pos}}
\right]
$$

where:

- $v$ is a surface vertex;
- $S_{\mathrm{site}}$ is the set of projected site seed vertices;
- $d_{\mathrm{surface}}$ is the distance along the surface;
- $r_{\mathrm{pos}}$ is the positive radius from `labels.hard_radius`;
- $\mathbf{1}[\cdot]$ is 1 if the condition is true, and 0 otherwise.

In words:

> A vertex is a hard positive if it is close enough to the projected Zn site on
> the surface.

This label is useful for strict binary evaluation.

---

## 13. Ignore mask

A hard boundary can be too sharp. For example, a vertex at distance 1.99 Å could
be labelled positive while another at 2.01 Å is labelled negative. This is often
too strict for a mesh projection problem.

The ignore mask defines an uncertain band around the positive region:

$$
\mathrm{ignore}(v) =
\mathbf{1}\left[
r_{\mathrm{pos}} < d_{\mathrm{surface}}(v, S_{\mathrm{site}})
\le r_{\mathrm{ignore}}
\right]
$$

where $r_{\mathrm{ignore}}$ is larger than $r_{\mathrm{pos}}$.

In words:

- inside $r_{\mathrm{pos}}$: clear positive;
- between $r_{\mathrm{pos}}$ and $r_{\mathrm{ignore}}$: ambiguous;
- outside $r_{\mathrm{ignore}}$: clear negative.

Hard positives take precedence. Therefore, if:

$$
y_{\mathrm{hard}}(v)=1
$$

then the vertex is not ignored.

The ignore mask is useful because it prevents uncertain boundary vertices from
being treated as confident negatives.

---

## 14. Soft vertex label

The soft label is a continuous value between 0 and 1. It expresses spatial
uncertainty.

The core surface-based soft label is:

$$
y_{\mathrm{soft}}(v) =
\max_{s \in S_{\mathrm{site}}}
\exp\left(
-\frac{d_{\mathrm{surface}}(v,s)^2}{2\sigma^2}
\right)
$$

where:

- $s$ is a seed vertex of the site;
- $\sigma$ controls how quickly the score decreases with distance;
- nearby vertices receive values close to 1;
- far vertices receive values close to 0.

This behaves like a smooth hill centered on the projected coordination site.

A simplified interpretation:

| Vertex position | Hard label | Ignore mask | Soft label |
|---|---:|---:|---:|
| Very close to site | 1 | 0 | close to 1 |
| Near boundary | 0 or 1 | maybe 1 | intermediate |
| Far from site | 0 | 0 | close to 0 |

The implementation also stores optional components based on Euclidean distances
to the nearest Zn and the nearest coordinating atom:

$$
\mathrm{score}_{\mathrm{Zn}}(v) =
\exp\left(
-\frac{d(v, \mathrm{nearest\ Zn})^2}{2\sigma_{\mathrm{Zn}}^2}
\right)
$$

$$
\mathrm{score}_{\mathrm{coord}}(v) =
\exp\left(
-\frac{d(v, \mathrm{nearest\ coordinating\ atom})^2}
{2\sigma_{\mathrm{coord}}^2}
\right)
$$

$$
\mathrm{score}_{\mathrm{geo}}(v) =
\exp\left(
-\frac{d_{\mathrm{surface}}(v, \mathrm{nearest\ seed})^2}
{2\sigma_{\mathrm{geo}}^2}
\right)
$$

For each site, the final soft score can be scaled by `site_confidence`. With
multiple accepted Zn sites, the maximum score over sites is stored.

The soft label can be used for:

- visualization of uncertainty;
- more tolerant evaluation;
- soft patch labels;
- optional auxiliary training losses.

The hard label remains the strict binary reference.

---

## 15. Patch labels

The model may operate on patches rather than directly on individual vertices.
A patch is a local neighborhood around a center vertex.

Because a patch can contain many vertices, there are several reasonable ways to
define whether the patch is positive. NNAF stores multiple definitions instead of
hiding a single choice.

The pipeline writes:

- `patch_label_hard_any`: positive if any vertex in the patch is hard-positive;
- `patch_label_hard_center`: positive if the patch center vertex is hard-positive;
- `patch_label_soft_max`: maximum soft label in the patch;
- `patch_label_soft_mean_topq`: mean of the top `q` soft labels in the patch;
- `patch_positive_fraction`: fraction of hard-positive vertices in the patch.

The maximum soft patch label is:

$$
y_{\mathrm{patch,soft}}(P) =
\max_{v \in P} y_{\mathrm{soft}}(v)
$$

where $P$ is a patch and $v$ runs over the vertices inside that patch.

Why multiple patch labels-

- `center` is conservative: it asks whether the patch center is positive.
- `any` is sensitive: it becomes positive if the patch touches the site.
- soft labels preserve uncertainty and are useful for analysis.

---


## 15.1 What does a patch prediction mean?

A MaSIF-style patch is centred on one surface vertex, but it contains several
nearby vertices. Therefore, a model prediction for a patch is not automatically
identical to a prediction for every vertex inside that patch.

In the NNAF preprocessing contract, patch row `i` is centered on vertex `i`.
This is stored explicitly in `patches/patch_center_vertex_ids.npy`, even though
it can be inferred from the row index.

It is useful to distinguish three related objects:

1. **Patch centre**: the vertex that defines the patch.
2. **Patch support**: the set of neighbouring vertices included in the patch.
3. **Patch score**: the model output for the whole patch.

Conceptually:

$$
P_i = \{v_i\} \cup \text{neighbours}(v_i)
$$

where $v_i$ is the central vertex and $P_i$ is the patch centred on it.
The model produces one score:

$$
\hat{y}_{\mathrm{patch}}(P_i)
$$

The interpretation depends on the patch label definition:

- If `patch_label_hard_center` is used, the score is interpreted as evidence
  that the **central vertex** belongs to the Zn-related region.
- If `patch_label_hard_any` is used, the score means that the **patch contains at
  least one positive vertex**, but not necessarily that the central vertex is
  positive.
- If a soft patch label is used, the score represents the degree to which the
  patch overlaps or approaches a Zn-related region.

When converting patch scores back to vertex scores, two assignments are
supported by the stored arrays. Central assignment gives the patch score only to
its center vertex:

$$
\hat{y}_{\mathrm{vertex}}(v_i) =
\hat{y}_{\mathrm{patch}}(P_i)
$$

Vertex pooling aggregates all patch scores from patches that contain a given
vertex:

$$
\hat{y}_{\mathrm{vertex}}(v) =
\mathrm{Pool}\left(\{\hat{y}_{\mathrm{patch}}(P_i): v \in P_i\}\right)
$$

`patch_center_vertex_ids.npy`, `patch_indices.npy`, `patch_mask.npy`, and
`patch_distances.npy` provide the information needed for central assignment,
unweighted pooling, or distance-weighted pooling.

## 16. MaSIF-style patches

MaSIF-style methods use local surface patches. Conceptually, a patch is:

```text
all vertices around a center vertex within a surface radius
```

The radius is usually measured on the surface, not through straight-line 3D
space. This is important because proteins have pockets, cavities, and curved
surfaces.

However, the original implementation can also cap the number of vertices in a
patch. Historically, this cap was often 200 vertices. NNAF makes this explicit
and configurable.

The relevant config parameters are:

- `patches.radius`;
- `patches.max_vertices`;
- `patches.vertex_selection_mode`;
- `patches.distance_type`;
- `patches.random_seed`;
- `patches.store_distances`.

---

## 17. Patch vertex selection modes

When more than `K = patches.max_vertices` vertices fall inside the patch radius,
NNAF can choose which vertices to keep in three ways.

### 17.1 `nearest`

Keep the `K` closest vertices to the patch center.

This is deterministic and preserves locality. It is the safest default when the
goal is local surface prediction.

```text
patch radius contains 350 vertices
max_vertices = 200
nearest mode keeps the 200 closest vertices
```

### 17.2 `random`

Randomly sample `K` vertices inside the patch radius, using a reproducible seed.

This can be useful as an experiment or data augmentation, but it is less
deterministic conceptually. It can preserve information from the outer part of
the patch, but it can also discard important nearby vertices.

### 17.3 `all`

Keep all vertices inside the patch radius. No cap is applied.

This is the closest interpretation of a pure radius-based patch. It can be
computationally expensive and produces variable patch sizes.

The following arrays are stored to make patch construction auditable:

- `patch_size`;
- `patch_effective_radius`;
- `patch_was_truncated`;
- `pre_truncation_patch_size`;
- `patch_distances`.

These files make it possible to answer questions such as:

- How many patches were truncated-
- What radius was effectively used after truncation?
- Are positive patches more often truncated than negative patches-
- Does the 200-vertex cap change the dataset-

---

## 18. Audit metrics

Each protein gets:

```text
stats/protein_summary.json
```

The dataset root gets:

```text
dataset_summary.csv
dataset_group_summary.csv
```

If splits exist, the pipeline also produces:

```text
dataset_summary_by_split.csv
```

`dataset_group_summary.csv` is a long-form grouped summary over positive and
negative proteins, and over split + label groups when split information exists.
For each numeric variable it reports count, mean, standard deviation, median,
quartiles, minimum, maximum, and IQR.

These summaries include size, mesh, patch, Zn, feature, and label metrics.

Examples:

### Mesh density

$$
\mathrm{density} =
\frac{n_{\mathrm{vertices}}}{\mathrm{surface\ area}}
$$

This measures how many mesh vertices exist per unit of surface area.

### Positive vertex fraction

$$
\mathrm{positive\ fraction} =
\frac{n_{\mathrm{positive\ vertices}}}{n_{\mathrm{vertices}}}
$$

This tells us how rare the positive class is on the surface.

These metrics are important because Zn-binding labels are usually very sparse.
Most vertices are negative.

---

## 19. Bias metrics

The model may appear to work for the wrong reason. For example, it could learn a
dataset shortcut such as:

```text
large protein -> probably positive
small protein -> probably negative
```

or:

```text
deep cavity -> probably Zn
flat surface -> probably not Zn
```

This would be a problem if the goal is to detect Zn-binding chemistry rather
than exploit dataset artifacts.

The file `dataset_bias_report.md` compares positive and negative proteins
globally and within available splits.

The file `dataset_audit_report.md` is the stable main preprocessing report.
For readability, the same content is also written as
`dataset_preprocessing_report.md`. The report adds an executive summary, run
status, split/label composition, a metric glossary, explicit separation between
pre-label and label-derived metrics, outlier tables, embedded SVG figures,
numeric summaries under each figure, concavity-specific interpretation,
optional global shortcut baselines, and practical recommendations. If a dataset was created with
`scripts/dataset/build_zinc_dataset.py`, the report also links nearby dataset
selection artefacts when available.

The report is generated with a shared Markdown renderer. All tables escape
literal `|`, backslashes and newlines inside cells, so long rejection reasons,
compound annotations or lists do not break Markdown rendering. A sibling
`dataset_audit_report.md.validation.txt` file is written after report
generation; it contains `OK` or warnings about table structure, missing figures
or broken table-of-contents links.

The audit report distinguishes two phases:

- **Dataset builder**: decides which proteins enter the dataset. In PDB-only
  mode it may not know final surface labels, patch labels, concavity features or
  `positive_patch_fraction`. Those metrics are marked as not available rather
  than inferred.
- **Final preprocessing audit**: runs after surfaces, features, Zn labels and
  patches have been generated. This is the place where
  `positive_patch_fraction`, `positive_vertex_fraction_hard`, soft-label
  summaries, concavity and feature distributions are interpreted.

For each figure shown in the report, NNAF writes a compact table with:

- n;
- mean;
- standard deviation;
- median;
- q25 and q75;
- IQR;
- minimum and maximum;
- number and fraction of IQR outliers;
- skewness.

Full versions of these tables are written under
`stats/figure_summaries/`. The statistical positive/negative comparison tables
also report:

- mean difference;
- mean ratio;
- Cohen's d;
- Cliff's delta;
- Mann-Whitney U p-value, if SciPy is available;
- Kolmogorov-Smirnov p-value, if SciPy is available.

The goal is to detect shortcuts such as:

- positive proteins being larger;
- positive proteins having more vertices;
- positive proteins having denser meshes;
- positive proteins having more truncated patches;
- positive proteins being more concave or pocket-like.

These metrics do not prove causality, but they identify risks that should be
checked before interpreting model performance.

The report includes dedicated explanations for the main bias statistics.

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

`SMD` and `BiasScore` should be interpreted primarily on pre-label variables.
Label-derived variables are shown for transparency, but they are expected to
differ between positives and negatives by construction.

For positive proteins, the final preprocessing audit also reports:

$$
positive\_patch\_fraction_i =
\frac{n_{positive\_patches,i}}
{n_{patches,i}}
$$

and:

$$
positive\_vertex\_fraction_i =
\frac{n_{positive\_vertices,i}}
{n_{vertices,i}}
$$

For Zn, both values are expected to be low because Zn-binding sites are usually
localized regions rather than whole-protein labels. Very large values should be
checked visually in the PLY viewer and against `zinc/zinc_sites.json`.

---


## 19.1 Dataset-level summaries and diagnostic plots

Per-protein reports are useful for debugging, but they are not enough to detect
systematic bias. The preprocessing pipeline generates dataset-level summaries
that aggregate proteins by split and by binary label.

`dataset_group_summary.csv` provides grouped summaries for:

- positive proteins;
- negative proteins;
- train positives and train negatives, if a split is available;
- test positives and test negatives, if a split is available.

For each group, the report includes count, mean, standard deviation, median,
quartiles, interquartile range, minimum and maximum. Important variables
include:

- number of atoms, residues, chains, vertices, faces and patches;
- surface area and mesh density;
- patch size, effective patch radius and truncation fraction;
- vertex coverage, i.e. how many patches contain each vertex;
- fraction of positive vertices and positive patches;
- feature distributions for charge, hbond, hphob, shape index and DDC;
- approximate concavity or cavity-related metrics.

The goal is to answer questions such as:

- Are positive proteins systematically larger than negative proteins-
- Do positive proteins have more vertices or denser meshes-
- Do positive proteins contain more concave or pocket-like regions-
- Are patches in positive proteins more often truncated by `max_vertices`-
- Is the train/test split balanced with respect to these implicit variables-

The pipeline exports final preprocessing figures as `.svg` by default when
`matplotlib` is available. SVG is used because it scales cleanly in academic
documents and avoids storing the same figure twice in PNG/SVG. PNG output can be
enabled explicitly in the YAML for debugging, but it is off by default.

Useful plots include:

- boxplots or violin plots comparing positive and negative proteins;
- histograms of each feature to check that feature generation is numerically
  reasonable;
- scatter plots such as `n_vertices` versus positive patch fraction;
- correlation heatmaps between global variables;
- grouped bar plots for positive vertex and patch fractions;
- ECDF plots for size-related variables when distributions are very skewed.

The report avoids unnecessary duplication: positive and negative proteins are
shown in the same figure when possible, and train/validation/test groups are
combined in a split+label plot when that remains readable.

The final preprocessing report expects, when the corresponding columns exist,
figures for:

- label sparsity: `positive_patch_fraction`,
  `positive_vertex_fraction_hard`, `n_positive_patches`,
  `n_positive_vertices_hard` and soft-label summaries;
- concavity: `mean_concavity`, `max_concavity` and
  `fraction_vertices_high_concavity` by label and by split;
- surface features: charge, hbond, hphob, shape index and DDC, both globally
  and grouped by label/split when possible;
- mesh and size: vertices, residues, chains, surface area and
  `n_vertices` versus `surface_area`;
- patch geometry: patch size, effective radius, truncation fraction and vertex
  coverage;
- correlations: one heatmap restricted to pre-label metrics and one audit-only
  heatmap that may include label-derived metrics.

These figures are not part of the model input. They are audit artefacts designed
to reveal shortcuts before training. If a simple classifier using only global
metadata such as size, surface area, mesh density or cavity score can separate
positive from negative proteins, then the learning task may contain a dataset
bias that must be reported and controlled. If a figure cannot be generated,
preprocessing continues and the warning is written to
`figures/figure_warnings.json` and `figure_warnings.json`.

## 20. Approximate cavity metrics

One concern is that Zn sites may often appear inside deep pockets or cavities.
If the model only learns to detect cavities, it may perform well on some cases
but fail on flatter Zn-binding regions.

NNAF therefore computes approximate cavity-related metrics.

The first internal proxy is local concavity:

$$
C(v) =
\frac{1}{|N(v)|}
\sum_{u \in N(v)}
(u-v) \cdot n_v
$$

where:

- $v$ is the vertex being evaluated;
- $N(v)$ is its one-ring mesh neighborhood;
- $u$ is a neighboring vertex;
- $n_v$ is the normal vector at $v$;
- $\cdot$ is the dot product.

Intuitively, this measures whether neighboring vertices tend to lie in the
direction of the normal or against it. Depending on normal orientation, this can
indicate whether the local surface behaves like a bump or a cavity.

The sign must be interpreted consistently within a dataset. The absolute value
and relative comparisons are often more useful than the raw sign.

Aggregates include:

- mean concavity;
- maximum concavity;
- fraction of high-concavity vertices;
- concavity near Zn.

This is not a full pocket detector. It is a lightweight proxy useful for dataset
auditing. More advanced options, such as convex-hull depth or fpocket
integration, can be added later.

---

## 21. Output format

The stable output contract is:

```text
output_root/
  dataset_summary.csv
  dataset_group_summary.csv
  dataset_summary_by_split.csv
  dataset_bias_report.md
  dataset_audit_report.md
  dataset_preprocessing_report.md
  validation_summary.json
  preprocessing_status.csv
  preprocessing_status.json
  preprocessing_run_summary.json
  figure_warnings.json
  figures/
    *.svg
    figure_warnings.json
  stats/
    figure_summaries/
      *.csv
  logs/
    protein_id.log
  protein_id/
    metadata.json
    surface/
      surface.ply
      source.pdb
      vertices.npy
      faces.npy
      normals.npy
    features/
      feature_matrix.npy
      feature_names.json
      charge.npy
      hbond.npy
      hphob.npy
      shape_index.npy
      ddc.npy
    zinc/
      zinc_sites.json
      vertex_label_hard.npy
      vertex_label_soft.npy
      vertex_label_ignore.npy
      nearest_site_id.npy
      distance_to_nearest_zn.npy
      distance_to_nearest_coord_atom.npy
      label_components.npz
    patches/
      patch_center_vertex_ids.npy
      patch_indices.npy
      patch_mask.npy
      patch_distances.npy
      patch_rho.npy
      patch_theta.npy
      patch_size.npy
      patch_effective_radius.npy
      patch_was_truncated.npy
      pre_truncation_patch_size.npy
      patch_labels.npz
    stats/
      protein_summary.json
      validation_report.json
```

The most important idea is that every output should be auditable. A future user
should be able to answer:

- Where did this label come from-
- Which Zn sites were accepted-
- Which Zn sites were rejected-
- How many vertices were marked positive-
- How large were the patches-
- Was the patch cap applied-
- Are positives and negatives different in global geometry-

### 21.1 Global files

| Path | Contents | Shape / dtype | Use |
|---|---|---|---|
| `dataset_summary.csv` | One row per processed protein with size, mesh, feature, Zn, patch, label, and concavity metrics. | CSV table; numeric columns are written as scalars. | Main dataset audit table and input for downstream bias checks. |
| `dataset_group_summary.csv` | Aggregated summaries by positive/negative label and by split + label when split metadata exists. | CSV table with `count`, `mean`, `std`, `median`, `q25`, `q75`, `min`, `max`, `IQR`. | Quickly detects group-level differences such as positives being larger or more concave. |
| `dataset_summary_by_split.csv` | Mean/std summaries per split when a split column exists. | CSV table. Optional; only written when split metadata is present. | Checks train/validation/test imbalance. |
| `dataset_bias_report.md` | Statistical report comparing positive vs negative groups, globally and within splits. | Markdown. Includes effect sizes and SciPy p-values when available. | Academic audit of possible shortcuts and dataset biases. |
| `dataset_audit_report.md` | Stable main preprocessing report with executive summary, run status, metric glossary, pre-label vs label-derived tables, outliers, explained figures, numeric summaries, concavity analysis, optional shortcut baseline, and recommendations. | Markdown. | Main document to read after a preprocessing run. |
| `dataset_preprocessing_report.md` | Same content as `dataset_audit_report.md`, written as an explicit final-preprocessing alias. | Markdown. | Useful when sharing only preprocessing artefacts with collaborators. |
| `validation_summary.json` | Global validation status. | JSON object with total errors/warnings and one entry per protein. | Confirms that generated arrays and metadata satisfy the output contract. |
| `preprocessing_status.csv` / `preprocessing_status.json` | Compact per-protein status table. | CSV/JSON with `success`, `failed`, or `skipped`, plus errors and log paths. | Operational tracking during large runs. |
| `preprocessing_run_summary.json` | Summary of this execution. | JSON with `total`, `success`, `skipped`, `failed`, `list_files`, `direct_proteins`, `deduplicated`, `num_workers`, timestamps, duration, and per-protein statuses. | Reproducibility record for a concrete run. |
| `figures/` | Diagnostic SVG plots such as combined label boxplots, split+label boxplots, feature distributions, scatter plots, composition bars, and correlation heatmaps. | `.svg` by default; warnings in `figures/figure_warnings.json`. | Visual bias inspection; these files are not model inputs. |
| `stats/figure_summaries/*.csv` | One numeric summary table per report figure. | CSV with `n`, mean, std, median, q25, q75, IQR, min, max, outlier counts/fractions, skewness and IQR bounds. | Reproducible numeric backing for every plotted distribution. |
| `figure_warnings.json` | Non-fatal figure-generation warnings copied at output root. | JSON list. | Quick check for missing columns or plotting issues. |
| `logs/protein_id.log` | Captured stdout/stderr for one protein, including MSMS/APBS messages. | Text log. Optional if per-protein logs are disabled. | Debugging without corrupting the progress bar. |

### 21.2 Per-protein metadata

| Path | Contents | Shape / dtype | Use |
|---|---|---|---|
| `protein_id/metadata.json` | Full provenance for one protein: schema version, source PDB, chains, counts, feature names, surface/patch/Zn/label parameters, accepted/rejected Zn counts, positive fractions, warnings, and the effective config. | JSON object. | First file to inspect when an output looks suspicious. It links the biological input, configuration, and generated arrays. |

### 21.3 `surface/`

| Path | Contents | Shape / dtype | Unit | Use |
|---|---|---|---|---|
| `surface/surface.ply` | Molecular surface mesh for visual inspection. It contains geometry and MaSIF-style vertex attributes when available. | PLY file. | Angstrom coordinates. | PLY viewer, debugging labels/features, visual quality checks. |
| `surface/source.pdb` | PDB file actually used as the source for the generated surface. It may be local, downloaded, extracted, or copied through the MaSIF work directory. | PDB text file. | Angstrom coordinates. | Provenance and manual comparison against the surface. |
| `surface/vertices.npy` | Surface vertex coordinates. Row `i` is vertex `v_i`. | `(N, 3)`, `float32`. | Angstrom. | Geometry input for features, labels, patches, visualization. |
| `surface/faces.npy` | Triangular mesh faces. Each row contains three vertex indices. | `(F, 3)`, `int32`. | Index values. | Mesh connectivity for geodesic distances, normals, and concavity. |
| `surface/normals.npy` | Per-vertex unit normal vectors. Row `i` corresponds to `vertices[i]`. | `(N, 3)`, `float32`. | Unitless direction. | Geometry features, approximate concavity, and visualization. |

`N` is the number of surface vertices and `F` is the number of triangular faces.

### 21.4 `features/`

| Path | Contents | Shape / dtype | Meaning and use |
|---|---|---|---|
| `features/feature_matrix.npy` | Main per-vertex feature matrix. | `(N, C)`, `float32`. | Model input for later datasets. `C` is the number of features, and column order is defined by `feature_names.json`; do not hardcode the order in model code. |
| `features/feature_names.json` | Names of the feature columns. | JSON list of strings, length `C`. | Stable mapping from `feature_matrix[:, j]` to a feature name. |
| `features/charge.npy` | Electrostatic potential / charge-related value per vertex. | `(N,)`, `float32`. | Roughly indicates whether a surface region is more electrically positive or negative. |
| `features/hbond.npy` | Hydrogen-bonding score per vertex. | `(N,)`, `float32`. | Captures a common weak interaction pattern in biomolecules. |
| `features/hphob.npy` | Hydrophobicity per vertex. | `(N,)`, `float32`. | Describes whether a local surface region tends to avoid or contact water. |
| `features/shape_index.npy` | Local shape descriptor. | `(N,)`, `float32`. | Encodes local geometry such as valley-like, saddle-like, or ridge-like surface shape. |
| `features/ddc.npy` | Distance-dependent curvature descriptor. | `(N,)`, `float32`. | Geometry feature related to local curvature and neighborhood structure. |

The individual feature files duplicate the columns of `feature_matrix.npy` in a
more convenient form for analysis and plotting.

### 21.5 `zinc/`

| Path | Contents | Shape / dtype | Unit | Use |
|---|---|---|---|---|
| `zinc/zinc_sites.json` | All Zn candidates, accepted and rejected. Each site records Zn coordinate, occupancy, chain, acceptance status, rejection reason, coordinating atoms/residues, donor counts, projected seed vertices, projection distances, site confidence, and numbers of positive/ambiguous vertices. | JSON list. | Angstrom for coordinates/distances. | Biological audit trail for every label. |
| `zinc/vertex_label_hard.npy` | Strict vertex-level ground truth. | `(N,)`, `uint8`, values `{0, 1}`. | Unitless. | `1` means clear Zn-site positive; `0` means not clear positive. |
| `zinc/vertex_label_soft.npy` | Continuous Zn proximity/confidence target. | `(N,)`, `float32`, values in `[0, 1]`. | Unitless. | Smooth target for uncertainty-aware training or analysis. It is not a calibrated probability. |
| `zinc/vertex_label_ignore.npy` | Ambiguous-region mask. | `(N,)`, `uint8`, values `{0, 1}`. | Unitless. | `1` marks vertices near the site boundary that should not be treated as confident negatives. |
| `zinc/nearest_site_id.npy` | Accepted Zn site id that gives the highest soft score, or `-1` when no accepted site exists. | `(N,)`, `int32`. | Site ids. | Links vertices back to site metadata. |
| `zinc/distance_to_nearest_zn.npy` | Euclidean distance from each vertex to the nearest accepted Zn ion. | `(N,)`, `float32`. | Angstrom. | Debugging, label analysis, and optional baselines. |
| `zinc/distance_to_nearest_coord_atom.npy` | Euclidean distance from each vertex to the nearest accepted coordinating atom. | `(N,)`, `float32`. | Angstrom. | Checks whether labels follow donor atoms rather than only Zn position. |
| `zinc/label_components.npz` | Components used to construct soft labels: `score_distance_to_zn`, `score_distance_to_coord_atoms`, `score_geodesic_from_site_seed`, and `distance_to_nearest_site_seed`. | Arrays mostly shaped `(N,)`; scores are `float32`. | Scores unitless; distances in Angstrom. | Debugging and methodological audits of soft-label construction. |

### 21.6 `patches/`

A patch `P_i` is the set of vertices around a center vertex `v_i`. Models may
consume patches as input units and produce one score per patch.

| Path | Contents | Shape / dtype | Unit | Use |
|---|---|---|---|---|
| `patches/patch_center_vertex_ids.npy` | Center vertex id for each patch. | `(P,)`, `int32`. | Vertex ids. | Usually `P = N` and patch `i` is centered on vertex `i`; the file is explicit to avoid ambiguity. |
| `patches/patch_indices.npy` | Vertex ids contained in each patch. Padding positions are `-1`. | `(P, Kmax)`, `int32`. | Vertex ids. | Defines patch membership for model inputs and vertex pooling. |
| `patches/patch_mask.npy` | Valid-position mask for `patch_indices`. | `(P, Kmax)`, `uint8`, values `{0, 1}`. | Unitless. | Distinguishes real vertices from padding. |
| `patches/patch_distances.npy` | Distance from patch center to each stored patch vertex. Padding entries are not valid. | `(P, Kmax)`, `float32`. | Angstrom; geodesic or Euclidean according to config and fallback. | Distance-weighted pooling or audit of patch geometry. |
| `patches/patch_rho.npy` | Local radial polar coordinate. | `(P, Kmax)`, `float32`. | Angstrom-like radial coordinate. | MaSIF-like polar kernels. |
| `patches/patch_theta.npy` | Local angular polar coordinate. | `(P, Kmax)`, `float32`. | Radians. | MaSIF-like angular kernels. |
| `patches/patch_size.npy` | Number of valid vertices after selection/capping. | `(P,)`, `int32`. | Count. | Checks patch density and padding. |
| `patches/patch_effective_radius.npy` | Distance of the farthest selected vertex from the center. | `(P,)`, `float32`. | Angstrom. | Audits whether `max_vertices` reduced the effective radius. |
| `patches/patch_was_truncated.npy` | Whether the patch had more vertices than the stored cap. | `(P,)`, `uint8`, values `{0, 1}`. | Unitless. | Measures how often the MaSIF cap changes neighborhoods. |
| `patches/pre_truncation_patch_size.npy` | Number of vertices inside the radius before applying `max_vertices`. | `(P,)`, `int32`. | Count. | Quantifies information lost by truncation. |
| `patches/patch_labels.npz` | Patch-level labels derived from vertex labels. | Each key has shape `(P,)`; hard labels are `uint8`, soft/fraction labels are `float32`. | Unitless. | Evaluation and localization analysis only; NNAF training must not use patch-level ground truth as a loss target. |

`Kmax` is `patches.max_vertices` for `nearest` and `random` modes. In `all`
mode it is the maximum natural patch size among all centers in that protein.
`patch_labels.npz` contains:

- `patch_label_hard_center`: `1` if the center vertex is hard-positive.
- `patch_label_hard_any`: `1` if any valid vertex in the patch is hard-positive.
- `patch_label_soft_max`: maximum vertex soft label in the patch.
- `patch_label_soft_mean_topq`: mean of the top `q` soft labels in the patch.
- `patch_positive_fraction`: fraction of valid patch vertices with hard label `1`.

### 21.7 `stats/`

| Path | Contents | Shape / dtype | Use |
|---|---|---|---|
| `stats/protein_summary.json` | Per-protein metrics: atom/residue/chain counts, vertex/face/patch counts, surface area, mesh density, patch truncation, label fractions, feature means/stds, Zn counts, and concavity metrics. | JSON object. | Source row for `dataset_summary.csv` and quick per-protein audit. |
| `stats/validation_report.json` | Automatic validation result for one protein. | JSON object with `status`, `n_errors`, `n_warnings`, and issue list. | Determines whether `--resume` can skip the protein safely. |

### 21.8 What does a patch prediction mean?

The primary ground truth is defined at vertex level. Patch labels are derived
from vertex labels, so the interpretation of a patch score depends on the target
used during training.

If `patch_label_hard_center` is used, a patch score means: "the neighborhood
around the center vertex looks Zn-like." This is the preferred semantics for
fine localization because the patch prediction can be assigned back to its
center vertex.

If `patch_label_hard_any` is used, a patch score means: "the patch contains at
least one Zn-like region." This can be useful for overlap experiments, but it
may label a patch positive even when its center is far from the Zn site.

Patch scores can be converted to vertex scores in two common ways.

Central assignment:

$$
s_{\mathrm{vertex}}(v_i) = s_{\mathrm{patch}}(P_i)
$$

Vertex pooling:

$$
s_{\mathrm{vertex}}(v) =
\mathrm{Pool}\left(\{s_{\mathrm{patch}}(P_i) : v \in P_i\}\right)
$$

The saved centers, indices, masks, and distances are sufficient for both
central assignment and distance-weighted vertex pooling.

---

## 22. Running the pipeline

Single protein:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --config NNAF/configs/preprocess/default.yaml
```

Multiple direct proteins:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A 2DEF_B 3GHI_A --config NNAF/configs/preprocess/default.yaml
```

Protein list:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml
```

Several protein lists in one run:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list data/Zn/train.txt data/Zn/test.txt data/Zn/val.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

`--protein-list` may also be repeated. Blank lines are ignored, comments
starting with `#` are ignored, and duplicate protein ids are removed by default
while preserving the first occurrence. Use `--no-deduplicate` only when duplicate
processing is intentional and output-directory collisions are understood.

Parallel protein list with resume:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

Local PDB:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --input-pdb path/to/1ABC.pdb --config NNAF/configs/preprocess/default.yaml
```

---


## 22.1 Parallel preprocessing

When a protein list contains many entries, processing them one by one wastes CPU
resources. The preprocessing entry point should therefore support parallel
execution at the protein level.

The implemented behaviour is:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 50
```

`--num-workers 1` is sequential. Values greater than one use
`ProcessPoolExecutor` with one protein as the unit of work. If the CLI flag is
omitted, the value is read from `parallel.num_workers` in `default.yaml`. Use
`--continue-on-error` to keep processing after a protein fails, and `--resume`
to skip proteins whose existing outputs already pass validation; the same
defaults can be configured through `parallel.continue_on_error` and
`parallel.resume_completed`.

During execution, the parent process shows a global progress bar when `tqdm` is
available. The bar advances when a protein finishes, not when it starts, and the
postfix reports `success`, `failed`, and `skipped` counts. If `tqdm` is not
installed, the fallback is a compact line per completed protein, for example
`[37/100] [OK] 1ABC_A`. Long MSMS/APBS logs remain in per-protein log files.

Each worker processes a different protein. Outputs must remain isolated per
protein so that temporary files, logs and generated arrays do not collide. A
parallel run should be equivalent to running the same proteins sequentially.

Important requirements are:

- each protein uses its own temporary directory;
- failures are recorded without deleting unrelated outputs;
- the global `dataset_summary.csv`, validation summary and audit plots are built
  after all workers finish;
- random operations, such as `random` patch subsampling, remain reproducible via
  per-protein seeds derived from `patches.random_seed` and `protein_id`;
- the number of workers is configurable and should not exceed the available CPU
  or I/O capacity;
- `preprocessing_status.csv` and `preprocessing_status.json` record
  `success`, `failed`, and `skipped` proteins.

For external tools such as MSMS or APBS, parallelism should be conservative by
default because these tools may be CPU- and I/O-heavy. Recommended starting
points are 1-2 workers on a laptop, 4-8 on a small workstation, and 16-50 only
on a large CPU node with enough memory and local scratch space. Do not simply
match the number of workers to the total CPU count if MSMS, APBS, temporary
files, or network storage become bottlenecks.

## 23. Validation

Validation runs automatically at the end of preprocessing unless:

```bash
--skip-checks
```

is provided for debugging.

The validator checks:

- expected files exist;
- array shapes are compatible;
- features do not contain NaN or infinity;
- hard labels are in `{0, 1}`;
- soft labels are in `[0, 1]`;
- ignore mask is in `{0, 1}`;
- patch dimensions are valid;
- patch caps are respected when required;
- metadata contains required fields;
- accepted Zn site metadata exists;
- positive-label consistency is reasonable.

Each protein receives:

```text
stats/validation_report.json
```

The output root receives:

```text
validation_summary.json
```

After the per-protein work has finished, the output root also receives:

```text
dataset_summary.csv
dataset_group_summary.csv
dataset_summary_by_split.csv
dataset_bias_report.md
dataset_audit_report.md
dataset_preprocessing_report.md
figures/
stats/figure_summaries/
figure_warnings.json
```

Existing outputs can be revalidated with:

```bash
python NNAF/scripts/preprocess/validate_preprocess.py --output-root NNAF/outputs/preprocess
```

For real proteins, validate at least:

- the surface has nonzero vertices and faces;
- features contain no NaN or infinity;
- Zn candidates are either accepted or rejected with explicit reasons;
- positive proteins with accepted Zn sites produce hard or soft positives;
- patch truncation fraction is understood;
- the dataset bias report does not reveal trivial train/test shortcuts.

---

## 24. Current limitations and TODOs

- Real surface generation still depends on the vendored MaSIF stack and external
  MSMS/APBS/reduce-style tools.
- Geodesic labels and patches use mesh shortest paths; very large surfaces may
  require streaming or batched implementations.
- Shape index may fall back to zeros if PyMeshLab curvature filters are missing.
- Local concavity is only a first approximation, not a complete pocket detector.
- Optional fpocket or convex-hull depth integration is not yet implemented.
- The old MaSIF modules are preserved with minimal import fixes. Further cleanup
  should happen only after downstream NNAF datasets and models have stabilized.

---

## 25. Practical interpretation

The preprocessing pipeline should not be treated as a black box. The most
important methodological decisions are:

1. how Zn candidates are accepted or rejected;
2. how atomic Zn-binding information is projected to the surface mesh;
3. how hard, soft, and ignore labels are constructed;
4. how patches are defined and truncated;
5. whether dataset-level shortcuts exist.

The goal is not only to create input tensors for a model. The goal is to create
an auditable representation where every label and every patch can be traced back
to explicit assumptions.
