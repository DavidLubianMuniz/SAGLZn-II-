"""
MILDSMIL: MIL model with DSMIL-like critical-instance aggregation.

Architecture:
    CNN (same as MILInstance) → instance embeddings
    Instance classifier (MLP) → per-instance scores
    DSMILAggregator → bag representation → bag logit

The instance classifier branch is always active (produces instance_logits for
evaluation/interpretability). The DSMIL aggregator provides the bag prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.poolers.BasePooler import BasePooler
from core.poolers.DSMILAggregator import DSMILAggregator
from core.utils.Models.CNN import CNN
from core.utils.Models.MLP import MLP
from core.utils.Utilities import models_return


class MILDSMIL(nn.Module):
    def __init__(
        self,

        # General params
        device: torch.device,
        eps: float,

        # CNN params
        rho: int,
        theta: int,
        emb_dim: int,
        n_rotations: int,
        n_cnn_mlp_layers: int,
        n_feats: int,
        n_conv_layers: int,
        n_conv_filters: int,
        conv_kernel_size: int,

        # Instance classifier params
        max_patch_batch: int,
        mlp_hidden_dims: list[int] | int | None = None,
        mlp_activation_fn: type[nn.Module] = nn.ReLU,

        # DSMIL params
        dsmil_hidden_dim: int = 128,
        dsmil_projection_dim: int | None = None,
        dsmil_similarity: str = "dot",
        dsmil_dropout: float = 0.0,

        # Pooler (accepted for Trainer compatibility, unused)
        pooler: BasePooler | None = None,
        pooler_mode: str | None = None,

        # Optional params
        output_mode: ModelOutput = ModelOutput.PROBABILITIES,
        init_temperature: float = 1.5,
        dropout_rate: float = 0.0,
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()

        self.eps = eps
        self.device = device
        self.output_mode = output_mode
        self.max_patch_batch = max_patch_batch

        hidden_dims = mlp_hidden_dims
        if hidden_dims is None:
            hidden_dims = [128, 64]

        # Shared CNN backbone (non-separated, like MILInstance)
        self.cnn = CNN(
            device=device,
            emb_dim=emb_dim,
            n_rhos=rho,
            n_thetas=theta,
            n_rotations=n_rotations,
            n_mlp_layers=n_cnn_mlp_layers,
            eps=eps,
            separated=False,
            n_feats=n_feats,
            n_conv_layers=n_conv_layers,
            n_conv_filters=n_conv_filters,
            conv_kernel_size=conv_kernel_size,
            normalization=normalization,
        )

        # Instance classifier: patch_embedding → instance_logit
        self.instance_classifier = MLP(
            input_dim=emb_dim,
            hidden_dims=hidden_dims,
            output_dim=1,
            dropout_rate=dropout_rate,
            activation_fn=mlp_activation_fn,
            normalization=normalization,
            eps=eps,
        )

        # DSMIL aggregator
        self.dsmil = DSMILAggregator(
            embed_dim=emb_dim,
            hidden_dim=dsmil_hidden_dim,
            projection_dim=dsmil_projection_dim,
            similarity=dsmil_similarity,
            dropout=dsmil_dropout,
        )

        self.temperature = nn.Parameter(torch.tensor(init_temperature))

    def forward(
        self,
        sample: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        runtime_device = next(self.parameters()).device
        n_patches = int(sample["input_feat"].shape[0])

        if n_patches == 0:
            bag_out = torch.zeros(1, device=runtime_device)
            patch_out = torch.empty((0, 1), device=runtime_device)
            return bag_out, patch_out, None, None

        patch_embeddings = self.cnn.process(sample, runtime_device, self.max_patch_batch, False)
        # patch_embeddings: (N, emb_dim)

        instance_logits = self.instance_classifier(patch_embeddings)  # (N, 1)

        bag_logit, dsmil_attention = self.dsmil(
            embeddings=patch_embeddings,
            instance_scores=instance_logits,
        )
        self.last_attention = dsmil_attention

        bag_logit = bag_logit / torch.clamp(self.temperature, min=self.eps, max=100.0)

        return models_return(
            bag_logit,
            instance_logits,
            None,
            patch_embeddings,
            self.output_mode,
            self.eps,
        )
