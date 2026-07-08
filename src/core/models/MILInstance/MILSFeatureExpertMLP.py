import torch
import torch.nn as nn

from core.models.AbstractFeatureMixer import AbstractFeatureMixer
from core.models.PairwiseFeatureInteractions import PairwiseFeatureInteractions
from core.utils.Models.CNN import CNN
from core.utils.Models.MLP import MLP
from core.poolers.BasePooler import BasePooler, PoolerMode
from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.utils.Utilities import models_return

class MILSFeatureExpertMLP(nn.Module):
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

        # MIL params

        pooler: BasePooler,
        pooler_mode: PoolerMode,
        output_mode: ModelOutput,
        max_patch_batch: int,
        mlp_hidden_dims: list[int] | int,
        mlp_activation_fn: nn.Module,
        
        gate_hidden_dims: list[int] | int,
        gate_activation_fn: nn.Module,

        use_residual: bool,
        residual_hidden_dims: list[int] | int,
        residual_activation_fn: nn.Module,

        # Optional params

        init_temperature: float = 1.5,
        dropout_rate: float = 0.0,
        normalization: Normalization | str = Normalization.LAYER,
        use_abstract_mixer: bool = False,
        n_abstract_features: int = 0,
        abstract_mixer_mode: str = "concat",
        abstract_mixer_norm: str = "softmax",
        abstract_mixer_temperature: float = 1.0,
        abstract_mixer_use_gates: bool = True,
        abstract_mixer_gate_l1: float = 1e-4,
        abstract_mixer_entropy_reg: float = 1e-3,
        abstract_mixer_diversity_reg: float = 1e-3,
        abstract_mixer_diversity_tau: float = 0.6,
        abstract_mixer_eps: float = 1e-8,
        use_pairwise_interactions: bool = False,
        pairwise_interaction_mode: str = "concat",
    ):
        super().__init__()

        self.eps             = eps
        self.device          = device
        self.pooler          = pooler
        self.pooler_mode     = pooler_mode
        self.output_mode     = output_mode
        self.max_patch_batch = max_patch_batch

        self.use_residual = bool(use_residual)
        self.original_n_feats = int(n_feats)
        self.pairwise_mixer = None
        self.abstract_mixer = None

        if use_pairwise_interactions:
            self.pairwise_mixer = PairwiseFeatureInteractions(
                in_features=int(n_feats),
                mode=str(pairwise_interaction_mode),
            )
            n_feats = self.pairwise_mixer.output_features

        if use_abstract_mixer:
            if int(n_abstract_features) < 1:
                raise ValueError("n_abstract_features must be >= 1 when use_abstract_mixer=True")
            self.abstract_mixer = AbstractFeatureMixer(
                in_features         = self.original_n_feats,
                n_abstract_features = int(n_abstract_features),
                mode                = abstract_mixer_mode,
                norm                = abstract_mixer_norm,
                temperature         = abstract_mixer_temperature,
                use_gates           = abstract_mixer_use_gates,
                gate_l1             = abstract_mixer_gate_l1,
                entropy_reg         = abstract_mixer_entropy_reg,
                diversity_reg       = abstract_mixer_diversity_reg,
                diversity_tau       = abstract_mixer_diversity_tau,
                eps                 = abstract_mixer_eps,
            )
            n_feats = self.abstract_mixer.output_features

        self.n_feats = int(n_feats)

        self.cnn_sep = CNN(
            device           = device,
            emb_dim          = emb_dim,
            n_rhos           = rho,
            n_thetas         = theta,
            n_rotations      = n_rotations,
            n_mlp_layers     = n_cnn_mlp_layers,
            eps              = eps,
            separated        = True,
            n_feats          = self.n_feats,
            n_conv_layers    = n_conv_layers,
            n_conv_filters   = n_conv_filters,
            conv_kernel_size = conv_kernel_size,
            normalization    = normalization,
        )

        self.experts = []
        for i in range(self.n_feats):
            self.experts.append(
                MLP(
                    input_dim     = emb_dim,
                    hidden_dims   = mlp_hidden_dims,
                    output_dim    = 1,
                    dropout_rate  = dropout_rate,
                    activation_fn = mlp_activation_fn,
                    normalization = normalization,
                    eps           = eps
                )
            )
        self.experts = nn.ModuleList(self.experts)

        self.gate = MLP(
            input_dim     = emb_dim * self.n_feats,
            hidden_dims   = gate_hidden_dims,
            output_dim    = self.n_feats,
            dropout_rate  = dropout_rate,
            activation_fn = gate_activation_fn,
            normalization = normalization,
            eps = eps
        )

        self.residual = None
        if use_residual:
            self.residual = MLP(
                input_dim     = emb_dim * self.n_feats,
                hidden_dims   = residual_hidden_dims,
                output_dim    = 1,
                dropout_rate  = dropout_rate,
                activation_fn = residual_activation_fn,
                normalization = normalization,
                eps = eps
            )

        self.temperature = nn.Parameter(torch.tensor(init_temperature))

    def _sample_with_abstract_features(self, sample: dict, runtime_device: torch.device) -> dict:
        if self.pairwise_mixer is None and self.abstract_mixer is None:
            return sample

        mixed_sample = dict(sample)
        input_feat = sample["input_feat"].to(runtime_device)

        if self.pairwise_mixer is not None:
            input_feat = self.pairwise_mixer(input_feat)

        if self.abstract_mixer is not None:
            input_feat = self.abstract_mixer(input_feat)

        mixed_sample["input_feat"] = input_feat
        return mixed_sample

    def regularization_loss(self) -> torch.Tensor:
        if self.abstract_mixer is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return self.abstract_mixer.regularization_loss()

    def abstract_mixer_regularization_components(self) -> dict[str, torch.Tensor]:
        if self.abstract_mixer is None:
            zero = torch.tensor(0.0, device=next(self.parameters()).device)
            return {
                "abstract_mixer_entropy": zero,
                "abstract_mixer_diversity": zero,
                "abstract_mixer_gate_l1": zero,
                "abstract_mixer_total": zero,
            }
        return self.abstract_mixer.regularization_components()

    def get_abstract_feature_summary(self, feature_names: list[str] | None = None) -> dict | None:
        if self.abstract_mixer is None:
            return None
        return self.abstract_mixer.inspect(feature_names=feature_names)

    def forward(
        self,
        sample: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:

        runtime_device = next(self.parameters()).device
        sample = self._sample_with_abstract_features(sample, runtime_device)
        feature_embeddings = self.cnn_sep.process(sample, runtime_device, self.max_patch_batch, False) # (n_patches, n_feats, emb_dim)
        
        patch_embeddings = feature_embeddings.reshape(feature_embeddings.shape[0], -1) # (n_patches, n_feats * emb_dim)

        feature_logits = [] # (n_patches, n_feats)
        for feat_idx, expert in enumerate(self.experts):
            feat_embedding = feature_embeddings[:, feat_idx, :] # (n_patches, emb_dim)
            feature_logits.append(expert(feat_embedding))       # (n_patches, 1)

        feature_logits  = torch.cat(feature_logits, dim=1)                                 # (n_patches, n_feats)
        feature_weights = torch.softmax(self.gate(patch_embeddings), dim=1)         # (n_patches, n_feats)
        instance_logits = torch.sum(feature_weights * feature_logits, dim=1, keepdim=True) # (n_patches, 1)

        if self.residual is not None:
            instance_logits = instance_logits + self.residual(patch_embeddings) # (n_patches, 1)

        # Bag logit is (1,)
        bag_logit, attention = self.pooler(
            input         = patch_embeddings if self.pooler_mode == PoolerMode.ATTENTION else instance_logits,
            input_to_pool = instance_logits,
            mode          = self.pooler_mode,
        )
        self.last_attention = attention

        bag_logit = bag_logit / torch.clamp(self.temperature, min=self.eps, max=100.0)

        return models_return(bag_logit, instance_logits, None, patch_embeddings, self.output_mode, self.eps)
