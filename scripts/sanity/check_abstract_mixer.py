from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from core.enums.ModelOutput import ModelOutput
from core.models.AbstractFeatureMixer import AbstractFeatureMixer
from core.models.MILInstance.MILSFeatureExpertMLP import MILSFeatureExpertMLP
from core.poolers.BasePooler import PoolerMode
from core.poolers.MaxPooler import MaxPooler


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _build_feature_expert(**kwargs) -> MILSFeatureExpertMLP:
    base = dict(
        device=torch.device("cpu"),
        eps=1e-8,
        rho=2,
        theta=2,
        emb_dim=4,
        n_rotations=1,
        n_cnn_mlp_layers=1,
        n_feats=5,
        n_conv_layers=1,
        n_conv_filters=4,
        conv_kernel_size=3,
        pooler=MaxPooler(),
        pooler_mode=PoolerMode.DIRECT,
        output_mode=ModelOutput.PROBABILITIES,
        max_patch_batch=16,
        mlp_hidden_dims=[4],
        mlp_activation_fn=nn.ReLU,
        gate_hidden_dims=[4],
        gate_activation_fn=nn.ReLU,
        use_residual=False,
        residual_hidden_dims=[4],
        residual_activation_fn=nn.ReLU,
        normalization="none",
    )
    base.update(kwargs)
    return MILSFeatureExpertMLP(**base)


def main() -> None:
    torch.manual_seed(7)

    disabled = _build_feature_expert(use_abstract_mixer=False)
    _assert(disabled.abstract_mixer is None, "Disabled mixer should not create a module.")
    _assert(disabled.n_feats == 5, "Disabled mixer must preserve n_feats.")

    replace = AbstractFeatureMixer(5, 3, mode="replace", norm="softmax")
    concat = AbstractFeatureMixer(5, 3, mode="concat", norm="softmax")

    x2 = torch.randn(11, 5, requires_grad=True)
    x3 = torch.randn(2, 11, 5, requires_grad=True)
    _assert(tuple(replace(x2).shape) == (11, 3), "replace mode should output K features.")
    _assert(tuple(concat(x2).shape) == (11, 8), "concat mode should output F + K features.")
    _assert(tuple(replace(x3).shape) == (2, 11, 3), "replace mode should support 3D input.")
    _assert(tuple(concat(x3).shape) == (2, 11, 8), "concat mode should support 3D input.")

    weights = replace.mixing_weights()
    _assert(torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-6), "softmax rows must sum to 1.")

    reg = replace.regularization_loss()
    _assert(reg.ndim == 0, "regularization_loss must be a scalar tensor.")
    loss = replace(x2).sum() + reg
    loss.backward()
    _assert(replace.mix_logits.grad is not None, "Gradients must flow to mix_logits.")

    single = AbstractFeatureMixer(5, 1, mode="replace", norm="softmax")
    _assert(single.regularization_components()["abstract_mixer_diversity"].item() == 0.0, "K=1 diversity must be zero.")

    summary = concat.inspect(feature_names=["shape_index", "ddc", "hbond", "charge", "hphob"])
    _assert(len(summary["abstract_features"]) == 3, "inspect() must return one row per abstract feature.")

    model_replace = _build_feature_expert(
        use_abstract_mixer=True,
        n_abstract_features=3,
        abstract_mixer_mode="replace",
    )
    _assert(model_replace.n_feats == 3, "FeatureExpert replace mode should use K effective features.")

    model_concat = _build_feature_expert(
        use_abstract_mixer=True,
        n_abstract_features=3,
        abstract_mixer_mode="concat",
    )
    _assert(model_concat.n_feats == 8, "FeatureExpert concat mode should use F + K effective features.")
    _assert(model_concat.regularization_loss().ndim == 0, "Model regularization must be scalar.")
    _assert(model_concat.get_abstract_feature_summary() is not None, "Model should expose mixer inspection.")

    for norm_name in ("entmax15", "sparsemax"):
        try:
            optional = AbstractFeatureMixer(5, 3, mode="replace", norm=norm_name)
            _ = optional(torch.randn(4, 5))
        except ImportError:
            raise

    print("AbstractFeatureMixer sanity checks passed.")


if __name__ == "__main__":
    main()
