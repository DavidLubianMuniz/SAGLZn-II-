# NNAF Models

This document describes the model architecture choices in NNAF. All models
follow a common contract:

```python
forward(sample: dict) -> (bag_logit, patch_scores, bag_embed, patch_embed)
```

## CNN backbone (common to all models)

All models share the same MaSIF-style geometric CNN with **polar binning**.
Instead of treating surface vertices as a 1D sequence, the CNN:

1. Uses learnable **Gaussian kernels** to bin per-vertex features into a polar
   grid of shape `(n_rhos, n_thetas)` based on each vertex's geodesic distance
   (rho) and angular coordinate (theta).
2. Evaluates several angular rotations.
3. Takes the maximum descriptor over rotations for rotational invariance, matching `modern_masif`.
4. Applies either a 2D CNN head or an MLP head to produce the final embedding.

This is controlled by `rho_bins`, `theta_bins`, `max_rho`, and `n_rotations`
in the model config.

## MILInstance

The simplest MIL model. Patches are processed by a shared CNN, then an MLP
classifies each patch. A pooler aggregates per-patch scores into a bag score.

**Config**: `model.name: mil_instance`

Key parameters: emb_dim, n_rotations, n_mlp_layers, mlp_hidden, pooler

## MILSInstanceMLP

Same as MILInstance but with separated CNN: each input feature gets its own
CNN branch. The CNN first returns `(patch, feature, emb_dim)` embeddings, then
the feature embeddings are concatenated before the instance MLP.

**Config**: `model.name: mils_instance_mlp`

## MILFeatExpert

Each input feature gets its own CNN branch and expert MLP. A gate network
learns to weight the experts. This is the NNAF equivalent of the
`modern_masif` `MILSFeatureExpertMLP` model. Optional abstract feature mixing
and pairwise interactions are disabled by default because they are experimental
extensions rather than part of the base parity path.

**Config**: `model.name: mil_feat_expert`

Key differences from MILInstance:

| Aspect | MILInstance | MILFeatExpert |
|--------|-------------|---------------|
| CNN mode | unified or separated | separated only |
| Instance MLPs | 1 shared MLP | 1 expert per feature |
| Gating | none | learnable gate network |
| Feature mixing | none | optional abstract mixer + pairwise |
| Regularization | none | only when optional mixer losses are enabled |

### Feature mixing

FeatExpert supports two optional pre-CNN feature transformations:

1. **PairwiseFeatureInteractions**: adds products x[i]*x[j] for all i<j.
   With 5 features, adds C(5,2)=10 pairwise terms.

2. **AbstractFeatureMixer**: learns K sparse abstract features as linear
   combinations of the original features. Supports concat (F+K) or replace (K)
   modes. Regularized with entropy sparsity, diversity, and gate L1.

Both are configured in the model config YAML.

### Regularization

The abstract mixer regularization loss is automatically added to the training
loss during `training_step`. It consists of:
- Entropy loss: encourages sparse mixing weights
- Diversity loss: pushes different abstract features to focus on different
  original features
- Gate L1: encourages gates to be either 0 or 1

## MILDSMIL

Uses a DSMIL-inspired critical-instance attention aggregator. The instance with
the highest score is selected as the "critical instance". Bag representation
is built by comparing all instances to it via learnable similarity.

**Config**: `model.name: mil_dsmil`

Key parameters: dsmil_hidden_dim, dsmil_projection_dim, dsmil_similarity

## MILTransMIL

Uses a lightweight Transformer encoder to allow instance interactions before
pooling. Supports CLS token pooling or mean pooling.

**Config**: `model.name: mil_transmil`

Key parameters: transmil_hidden_dim, transmil_num_layers, transmil_num_heads,
transmil_use_cls_token, transmil_pooling, transmil_max_instances
