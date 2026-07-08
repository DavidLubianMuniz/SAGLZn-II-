import torch
import torch.nn as nn

from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.poolers.BasePooler import BasePooler, PoolerMode
from core.utils.Models.CNN import CNN
from core.utils.Models.MLP import MLP
from core.utils.Utilities import models_return


class MILSHybridMLP(nn.Module):
    def __init__(
        self,

        # General params

        device: torch.device,
        eps: float,

        # CNN params

        rho: int,
        theta: int,
        n_rotations: int,
        n_cnn_mlp_layers: int,
        n_feats: int,
        emb_dim: int | None = None,
        n_conv_layers: int = 1,
        n_conv_filters: int = 32,
        conv_kernel_size: int = 3,

        # MIL params

        pooler: BasePooler | None = None,
        pooler_mode: PoolerMode = PoolerMode.ATTENTION,
        output_mode: ModelOutput = ModelOutput.PROBABILITIES,
        max_patch_batch: int = 3000,
        mlp_hidden_dims: list[int] | int | None = None,
        mlp_activation_fn: type[nn.Module] = nn.ReLU,
        fusion_hidden_dims: list[int] | int | None = None,
        fusion_activation_fn: type[nn.Module] = nn.ReLU,
        fusion_type: str = "emb+logit",

        # Backward-compatible optional explicit poolers

        inst_pooler: BasePooler | None = None,
        emb_pooler: BasePooler | None = None,
        inst_pooler_mode: PoolerMode | None = None,
        emb_pooler_mode: PoolerMode | None = None,
        mlp_hidden_dim: list[int] | int | None = None,

        # Optional params

        init_temperature: float = 1.5,
        dropout_rate: float = 0.0,
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()

        if fusion_type not in {"emb+logit", "emb+prob", "emb+logit+prob"}:
            raise ValueError(
                "Invalid fusion type: "
                f"{fusion_type}. Must be one of 'emb+logit', 'emb+prob', 'emb+logit+prob'."
            )

        self.device = device
        self.eps = eps
        self.output_mode = output_mode
        self.max_patch_batch = max_patch_batch
        self.fusion_type = fusion_type

        self.inst_pooler = inst_pooler or pooler
        if self.inst_pooler is None:
            raise ValueError("MILSHybridMLP needs either pooler or inst_pooler.")

        self.emb_pooler = emb_pooler
        self.inst_pooler_mode = inst_pooler_mode or pooler_mode
        self.emb_pooler_mode = emb_pooler_mode or PoolerMode.DIRECT

        cnn_emb_dim = emb_dim if emb_dim is not None else rho * theta
        flat_dim = cnn_emb_dim * n_feats

        instance_hidden_dims = mlp_hidden_dims if mlp_hidden_dims is not None else mlp_hidden_dim
        if instance_hidden_dims is None:
            instance_hidden_dims = [max(cnn_emb_dim, n_feats), n_feats]

        if fusion_hidden_dims is None:
            fusion_hidden_dims = [max(cnn_emb_dim, n_feats), n_feats]

        self.cnn_sep = CNN(
            device=device,
            emb_dim=cnn_emb_dim,
            n_rhos=rho,
            n_thetas=theta,
            n_rotations=n_rotations,
            n_mlp_layers=n_cnn_mlp_layers,
            eps=eps,
            separated=True,
            n_feats=n_feats,
            n_conv_layers=n_conv_layers,
            n_conv_filters=n_conv_filters,
            conv_kernel_size=conv_kernel_size,
            normalization=normalization,
        )

        self.instance_mlp = MLP(
            input_dim=flat_dim,
            hidden_dims=instance_hidden_dims,
            output_dim=1,
            dropout_rate=dropout_rate,
            activation_fn=mlp_activation_fn,
            normalization=normalization,
            eps=eps,
        )

        fusion_extra_dim = 2 if fusion_type == "emb+logit+prob" else 1
        self.fusion_mlp = MLP(
            input_dim=flat_dim + fusion_extra_dim,
            hidden_dims=fusion_hidden_dims,
            output_dim=1,
            dropout_rate=dropout_rate,
            activation_fn=fusion_activation_fn,
            normalization=normalization,
            eps=eps,
        )

        self.temperature = nn.Parameter(torch.tensor(init_temperature))

    def _pool_embeddings(self, patch_embeddings: torch.Tensor) -> torch.Tensor:
        if self.emb_pooler is None:
            return patch_embeddings.mean(dim=0)

        bag_emb, _ = self.emb_pooler(
            input=patch_embeddings,
            input_to_pool=patch_embeddings,
            mode=self.emb_pooler_mode,
        )
        return bag_emb.reshape(-1)

    def forward(
        self,
        sample: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        runtime_device = next(self.parameters()).device
        n_patches = int(sample["input_feat"].shape[0])

        if n_patches == 0:
            bag_out = torch.zeros(1, device=runtime_device)
            patch_out = torch.empty((0, 1), device=runtime_device)
            return bag_out, patch_out, None, None

        embeddings = self.cnn_sep.process(sample, runtime_device, self.max_patch_batch, False)
        patch_embeddings = embeddings.reshape(embeddings.shape[0], -1)

        bag_emb = self._pool_embeddings(patch_embeddings)
        instance_logits = self.instance_mlp(patch_embeddings)

        bag_logit, attention = self.inst_pooler(
            input=patch_embeddings if self.inst_pooler_mode == PoolerMode.ATTENTION else instance_logits,
            input_to_pool=instance_logits,
            mode=self.inst_pooler_mode,
        )
        self.last_attention = attention

        ctmp = torch.clamp(self.temperature, min=self.eps, max=100.0)
        bag_logit_feat = bag_logit.reshape(-1)
        bag_prob_feat = torch.sigmoid(bag_logit_feat / ctmp).clamp(self.eps, 1.0 - self.eps)

        if self.fusion_type == "emb+logit":
            fusion_input = torch.cat([bag_emb, bag_logit_feat], dim=0)
        elif self.fusion_type == "emb+prob":
            fusion_input = torch.cat([bag_emb, bag_prob_feat], dim=0)
        else:
            fusion_input = torch.cat([bag_emb, bag_logit_feat, bag_prob_feat], dim=0)

        fused_bag_logit = self.fusion_mlp(fusion_input.unsqueeze(0)).reshape(-1)
        fused_bag_logit = fused_bag_logit / ctmp

        return models_return(
            fused_bag_logit,
            instance_logits,
            bag_emb,
            patch_embeddings,
            self.output_mode,
            self.eps,
        )
