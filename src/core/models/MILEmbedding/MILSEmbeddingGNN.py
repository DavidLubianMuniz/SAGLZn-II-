import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn

from modern_masif.src.core.utils.Models.CNN import CNN
from torch_geometric.data import Data
from core.poolers.BasePooler import BasePooler
from core.enums.Normalization import Normalization
from core.utils.Models.Normalization import build_normalization


class MILSEmbeddingGNN(nn.Module):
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

        # MIL params

        pooler: BasePooler,
        max_patch_batch: int,

        # GNN params

        gnn_heads: int,
        gnn_layers: int,
        gnn_graph_type: str = "knn",
        gnn_threshold: float = 8,

        # Optional params

        init_temperature: float = 1.5,
        dropout_rate: float = 0.0,
        normalization: Normalization | str = Normalization.LAYER,
    ):
        super().__init__()

        self.device = device
        self.eps = eps

        self.rho = rho
        self.theta = theta
        self.n_rotations = n_rotations
        self.n_cnn_mlp_layers = n_cnn_mlp_layers
        self.n_feats = n_feats

        self.pooler = pooler
        self.max_patch_batch = max_patch_batch

        self.gnn_heads = gnn_heads
        self.n_gnn_layers = gnn_layers
        self.gnn_graph_type = gnn_graph_type
        self.gnn_threshold = gnn_threshold

        self.init_temperature = init_temperature
        self.dropout_rate = dropout_rate

        self.cnn_sep = CNN(
            device=device,
            emb_dim=rho * theta,
            n_rhos=rho,
            n_thetas=theta,
            n_rotations=n_rotations,
            n_mlp_layers=n_cnn_mlp_layers,
            eps=eps,
            separated=True,
            n_feats=n_feats,
            normalization=normalization,
        )

        n_gauss = rho * theta
        gnn_input_dim = n_gauss * n_feats

        hidden_dims = [gnn_input_dim]
        for _ in range(self.n_gnn_layers):
            next_dim = max(hidden_dims[-1] // 2, 16)
            hidden_dims.append(next_dim)

        self.gnn_layers = nn.ModuleList()
        for i in range(self.n_gnn_layers):
            in_ch = hidden_dims[i]
            out_ch = hidden_dims[i + 1]
            heads = gnn_heads if i == 0 else 1

            conv = pyg_nn.GATConv(
                in_ch,
                out_ch,
                heads=heads,
                dropout=dropout_rate,
                concat=False
            )
            self.gnn_layers.append(conv)

        self.fcs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        MLP_dims = [hidden_dims[-1] // 2, 9, 7, 2, 1]
        current_dim = hidden_dims[-1]

        for next_dim in MLP_dims:
            fc = nn.Linear(current_dim, next_dim)
            if next_dim == 1:
                nn.init.xavier_uniform_(fc.weight)
            else:
                nn.init.kaiming_uniform_(fc.weight, mode='fan_out', nonlinearity='relu')
            fc.bias.data.zero_()
            self.fcs.append(fc)

            if next_dim != 1:
                self.norms.append(build_normalization(normalization, next_dim, eps=1e-5, dims=1))
                self.dropouts.append(nn.Dropout(dropout_rate))

            current_dim = next_dim

        self.dropout = nn.Dropout(dropout_rate)
        self.temperature = nn.Parameter(torch.tensor(init_temperature))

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

    def forward(
        self,
        sample: dict
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        input_feat                 = sample['input_feat'].to(self.device)
        rho_coords                 = sample['rho_coords'].to(self.device)
        theta_coords               = sample['theta_coords'].to(self.device)
        mask                       = sample['mask'].to(self.device)
        geo_ordered_neighbors_idx  = sample['geo_ordered_neighbors_idx']
        geo_ordered_neighbors_dist = sample['geo_ordered_neighbors_dist']

        if geo_ordered_neighbors_idx is None or geo_ordered_neighbors_dist is None:
            raise ValueError("Geodesic graph data is required for MILSEmbeddingGNN.")

        geo_ordered_neighbors_idx  = geo_ordered_neighbors_idx.to(self.device)
        geo_ordered_neighbors_dist = geo_ordered_neighbors_dist.to(self.device)

        N_patches = input_feat.shape[0]
        if N_patches == 0:
            zero = torch.tensor(0.0, device=self.device)
            return zero, None, None, None

        embeddings = []
        for i in range(0, N_patches, self.max_patch_batch):
            input_feats_chunk = input_feat[i:i + self.max_patch_batch]
            rho_chunk         = rho_coords[i:i + self.max_patch_batch]
            theta_chunk       = theta_coords[i:i + self.max_patch_batch]
            mask_chunk        = mask[i:i + self.max_patch_batch]

            chunk_emb = self.cnn_sep(input_feats_chunk, rho_chunk, theta_chunk, mask_chunk)
            embeddings.append(chunk_emb)

        h = torch.cat(embeddings, dim=0) # (N_patches, n_gauss, n_feats)
        h = h.view(N_patches, -1)        # (N_patches, n_gauss * n_feats)

        edge_index = self._build_graph_from_geodesic(
            geo_ordered_neighbors_idx,
            geo_ordered_neighbors_dist
        )

        data = Data(x=h, edge_index=edge_index)

        x = data.x
        for layer in self.gnn_layers:
            x = layer(x, data.edge_index)
            x = F.elu(x)
            x = self.dropout(x)

        self.pooler.prepare_sample(sample, device=x.device)
        try:
            bag_emb, a = self.pooler.split_output(self.pooler(x)) # (gnn_output_dim,)
        finally:
            self.pooler.clear_context()

        h = bag_emb.unsqueeze(0)
        for i, fc in enumerate(self.fcs):
            h = fc(h)
            if i < len(self.fcs) - 1:
                h = F.relu(h)
                h = self.norms[i](h)
                h = self.dropouts[i](h)

        bag_logit = h.squeeze(0) # (1,)

        ctmp = torch.clamp(self.temperature, min=self.eps, max=100.0)
        bag_prob = torch.sigmoid(bag_logit / ctmp)
        bag_prob = torch.clamp(bag_prob, min=1e-6, max=1.0 - 1e-6)

        return bag_prob, a, bag_emb, x
