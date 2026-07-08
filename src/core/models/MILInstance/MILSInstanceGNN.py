import torch
import torch.nn as nn

from torch_geometric.data import Data
from core.utils.Models.MLP import MLP
from core.utils.Models.GNN import GNN
from modern_masif.src.core.utils.Models.CNN import CNN
from core.enums.Normalization import Normalization
from core.poolers.BasePooler import BasePooler, PoolerMode
from modern_masif.src.core.utils.Utilities import ModelReturnMode, models_return

class MILSInstanceGNN(nn.Module):
    def __init__(
        self,

        # General params

        device: torch.device,          # Device to run the model on
        eps: float,                    # Small value to prevent division by zero in normalization layers

        # CNN params

        rho: int,                      # Number of radius bins for the CNN
        theta: int,                    # Number of angle bins for the CNN
        emb_dim: int,                  # Embedding dimension for the CNN output
        n_rotations: int,              # Number of rotations for the CNN
        n_cnn_mlp_layers: int,         # Number of MLP layers in the CNN
        n_feats: int,                  # Number of input features for the CNN
        n_conv_layers: int,            # Number of convolutional layers ( > 1 use 2D CNN)
        n_conv_filters: int,           # Number of filters in convolutional layers (if n_conv_layers > 1).
        conv_kernel_size: int,         # Kernel size for convolutional layers (if n_conv_layers > 1).

        # MIL params

        pooler: BasePooler,            # Pooler to aggregate instance-level predictions into a bag-level prediction
        max_patch_batch: int,          # Max number of patches to process at once
        pooler_mode: PoolerMode,
        output_mode: ModelReturnMode,

        mlp_hidden_dims: list[int] | int,
        mlp_activation_fn: nn.Module,

        gnn_heads: int,                # Amount of attention heads for the GAT layers
        gnn_layers: int,               # Amount of GNN layers to use
        gnn_graph_type: str,           # Type of graph to build for the GNN. "knn" for k-nearest neighbors, "geodesic_radius" for connecting patches within a certain geodesic distance.
        gnn_threshold: float,          # For knn graph, number of neighbors k. For geodesic radius graph, radius in angstroms.
        gnn_add_self_loops: bool,      # Whether to add self loops in the GNN graph construction
        gnn_residual: bool,            # Whether to use residual connections in the GNN layers
        gnn_edge_dim: int,             # If using edge features in the GNN, dimension of those features. If None, no edge features are used.
        gnn_activation_fn: nn.Module,  # Activation function to use in the GNN layers

        # Optional params

        init_temperature: float = 1.5, # Initial temperature for scaling logits before pooling
        dropout_rate: float     = 0.0, # Dropout rate for instance-level classifier
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()
   
        self.eps              = eps
        self.device           = device
        self.pooler           = pooler
        self.pooler_mode      = pooler_mode
        self.output_mode      = output_mode
        self.gnn_threshold    = gnn_threshold
        self.gnn_graph_type   = gnn_graph_type
        self.max_patch_batch  = max_patch_batch

    
        # Create the first CNN that processes each feature separately and the second CNN that processes all features together

        self.cnn_sep = CNN(
            device           = device,
            emb_dim          = emb_dim,
            n_rhos           = rho,
            n_thetas         = theta,
            n_rotations      = n_rotations,
            n_mlp_layers     = n_cnn_mlp_layers,
            eps              = eps,
            separated        = True,
            n_feats          = n_feats,
            n_conv_layers    = n_conv_layers,
            n_conv_filters   = n_conv_filters,
            conv_kernel_size = conv_kernel_size,
            normalization    = normalization,
        )

        # Create the GNN layers

        self.gnn = GNN(
            input_dim      = emb_dim * n_feats, 
            hidden_dims    = gnn_layers, 
            output_dim     = (emb_dim * n_feats) // 4, 
            activation_fn  = gnn_activation_fn, 
            heads          = gnn_heads, 
            dropout_rate   = dropout_rate, 
            add_self_loops = gnn_add_self_loops, 
            edge_dim       = gnn_edge_dim, 
            residual       = gnn_residual
        )

        # Create the final MLP layers for instance-level classification

        self.mlp = MLP(
            input_dim     = (emb_dim * n_feats) // 4,
            hidden_dims   = mlp_hidden_dims,
            output_dim    = 1,
            dropout_rate  = dropout_rate,
            activation_fn = mlp_activation_fn,
            normalization = normalization,
            eps           = eps
        )

        self.temperature = nn.Parameter(torch.tensor(init_temperature))

    def forward(
        self,
        sample: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: 
        
        embeddings, geo_ordered_neighbors_idx, geo_ordered_neighbors_dist = self.cnn_sep.process(sample, self.device, self.max_patch_batch, True) # (n_patches, n_feats, emb_dim)
        
        patch_embeddings = embeddings.reshape(embeddings.shape[0], -1) # (n_patches, n_feats * emb_dim)

        edge_index = self._build_graph_from_geodesic(
            geo_ordered_neighbors_idx,
            geo_ordered_neighbors_dist
        )

        data = Data(x=patch_embeddings, edge_index=edge_index)

        patch_embeddings = self.gnn(data.x) # (n_patches, (n_feats * emb_dim) // 4)

        instance_logits = self.mlp(patch_embeddings) # (n_patches, 1)

        # Bash logit is (1,)
        bag_logit, _ = self.pooler(
            input         = patch_embeddings if self.pooler_mode == PoolerMode.ATTENTION else instance_logits,
            input_to_pool = instance_logits,
            mode          = self.pooler_mode,
        )

        bag_logit = bag_logit / torch.clamp(self.temperature, min=self.eps, max=100.0)
        
        return models_return(bag_logit, instance_logits, None, patch_embeddings, self.output_mode, self.eps)
    
    def _build_graph_from_geodesic(self, geo_idx: torch.Tensor, geo_dist: torch.Tensor) -> torch.Tensor:
        edge_src = []
        edge_dst = []

        N = geo_idx.shape[0]

        if self.gnn_graph_type == "knn":
            k = int(self.gnn_threshold)

            for i in range(N):
                neighbors = geo_idx[i]
                valid     = neighbors >= 0
                neighbors = neighbors[valid][:k]

                if neighbors.numel() == 0:
                    continue

                src = torch.full((neighbors.numel(),), i, dtype=torch.long, device=geo_idx.device)
                edge_src.append(src)
                edge_dst.append(neighbors)

        elif self.gnn_graph_type == "geodesic_radius":
            radius = float(self.gnn_threshold)

            for i in range(N):
                neighbors = geo_idx[i]
                distances = geo_dist[i]

                valid     = (neighbors >= 0) & torch.isfinite(distances) & (distances < radius)
                neighbors = neighbors[valid]

                if neighbors.numel() == 0:
                    continue

                src = torch.full((neighbors.numel(),), i, dtype=torch.long, device=geo_idx.device)
                edge_src.append(src)
                edge_dst.append(neighbors)

        else:
            raise ValueError(f"Unknown gnn_graph_type: {self.gnn_graph_type}")

        if len(edge_src) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=geo_idx.device)

        edge_src = torch.cat(edge_src, dim=0)
        edge_dst = torch.cat(edge_dst, dim=0)

        not_self = edge_src != edge_dst
        edge_src = edge_src[not_self]
        edge_dst = edge_dst[not_self]

        edge_index = torch.stack([edge_src, edge_dst], dim=0)
        return edge_index.contiguous()
