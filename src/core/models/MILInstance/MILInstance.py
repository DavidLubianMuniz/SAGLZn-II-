import torch
import torch.nn as nn

from core.enums.ModelOutput import ModelOutput
from core.enums.Normalization import Normalization
from core.poolers.BasePooler import BasePooler, PoolerMode
from core.utils.Models.CNN import CNN
from core.utils.Models.MLP import MLP
from core.utils.Utilities import models_return


class MILInstance(nn.Module):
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
        max_patch_batch: int,
        fcs_dims: list[int] | int | None = None,

        # Optional params

        pooler_mode: PoolerMode = PoolerMode.ATTENTION,
        output_mode: ModelOutput = ModelOutput.PROBABILITIES,
        mlp_hidden_dims: list[int] | int | None = None,
        mlp_activation_fn: type[nn.Module] = nn.ReLU,
        init_temperature: float = 1.5,
        dropout_rate: float = 0.0,
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()

        self.device = device
        self.eps = eps
        self.pooler = pooler
        self.pooler_mode = pooler_mode
        self.output_mode = output_mode
        self.max_patch_batch = max_patch_batch

        hidden_dims = fcs_dims if fcs_dims is not None else mlp_hidden_dims
        if hidden_dims is None:
            hidden_dims = [128, 64]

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

        self.mlp = MLP(
            input_dim=emb_dim,
            hidden_dims=hidden_dims,
            output_dim=1,
            dropout_rate=dropout_rate,
            activation_fn=mlp_activation_fn,
            normalization=normalization,
            eps=eps,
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
        instance_logits = self.mlp(patch_embeddings)

        bag_logit, attention = self.pooler(
            input=patch_embeddings if self.pooler_mode == PoolerMode.ATTENTION else instance_logits,
            input_to_pool=instance_logits,
            mode=self.pooler_mode,
        )
        self.last_attention = attention

        bag_logit = bag_logit / torch.clamp(self.temperature, min=self.eps, max=100.0)

        return models_return(
            bag_logit,
            instance_logits,
            None,
            patch_embeddings,
            self.output_mode,
            self.eps,
        )
