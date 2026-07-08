from collections.abc import Hashable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn

from core.poolers.BasePooler import BasePooler

class GraphAttentionPooler(BasePooler):
    """
    Graph-aware pooling over instance tensors of shape (N, D).

    The graph is provided separately through:
    - register_graph() + set_active_graph() for cached usage
    - prepare_graph() for direct tensor usage
    - prepare_sample() as the convenience hook used by the models

    The learned attention is computed from graph-contextualized node features,
    while the returned pooled tensor is the weighted sum of the original input,
    matching the semantics of the other poolers in the repository.
    """

    def __init__(
        self,
        input_dim: int            = 1,
        graph_type: str           = "knn",
        threshold: float          = 8.0,
        hidden_dim: int           = 16,
        n_gnn_layers: int         = 2,
        heads: int                = 2,
        dropout_rate: float       = 0.0,
        use_gatv2: bool           = True,
        use_edge_attr: bool       = True,
        distance_encoding: str    = "inverse",
        rbf_kernels: int          = 8,
        attention_hidden_dim: int = 16,
        return_attention: bool    = False,
        undirected: bool          = True,
        add_self_loops: bool      = True,
        eps: float                = 1e-8,
    ):
        super().__init__()

        if input_dim < 1:
            raise ValueError(f"GraphAttentionPooler expected input_dim >= 1, got {input_dim}.")

        self.input_dim            = input_dim
        self.graph_type           = graph_type
        self.threshold            = threshold
        self.hidden_dim           = hidden_dim
        self.n_gnn_layers         = n_gnn_layers
        self.heads                = heads
        self.dropout_rate         = dropout_rate
        self.use_gatv2            = use_gatv2
        self.use_edge_attr        = use_edge_attr
        self.distance_encoding    = distance_encoding
        self.rbf_kernels          = rbf_kernels
        self.attention_hidden_dim = attention_hidden_dim
        self.return_attention     = return_attention
        self.undirected           = undirected
        self.add_self_loops       = add_self_loops
        self.eps                  = eps

        self.graph_cache_cpu: dict[Hashable, dict[str, torch.Tensor | None]] = {}

        self.active_sample_id: Hashable | None = None
        self.active_graph: dict[str, torch.Tensor | None] | None = None
        self.active_device: torch.device | None = None

        edge_dim = None
        if self.use_edge_attr:
            if self.distance_encoding in {"raw", "inverse"}:
                edge_dim = 1
            elif self.distance_encoding == "rbf":
                edge_dim = self.rbf_kernels

        conv_cls = pyg_nn.GATv2Conv if self.use_gatv2 else pyg_nn.GATConv

        self.gnn_layers = nn.ModuleList()
        current_dim = self.input_dim

        for layer_idx in range(self.n_gnn_layers):
            is_last = layer_idx == self.n_gnn_layers - 1
            out_dim = self.hidden_dim
            concat  = not is_last

            conv = conv_cls(
                in_channels    = current_dim,
                out_channels   = out_dim,
                heads          = self.heads,
                concat         = concat,
                dropout        = self.dropout_rate,
                edge_dim       = edge_dim,
                add_self_loops = False,
            )
            self.gnn_layers.append(conv)

            current_dim = out_dim * self.heads if concat else out_dim

        self.dropout = nn.Dropout(self.dropout_rate)

        self.att_mlp = nn.Sequential(
            nn.Linear(current_dim, self.attention_hidden_dim),
            nn.Tanh(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.attention_hidden_dim, 1)
        )

    def register_graph(self, sample_id: Hashable, geo_idx: torch.Tensor, geo_dist: torch.Tensor) -> None:
        if sample_id is None:
            raise ValueError("register_graph() requires a non-null sample_id.")

        if sample_id in self.graph_cache_cpu:
            return

        self.graph_cache_cpu[sample_id] = self._build_prepared_graph(geo_idx, geo_dist)

    def prepare_graph(self, geo_idx: torch.Tensor, geo_dist: torch.Tensor, device: torch.device) -> None:
        prepared_graph = self._build_prepared_graph(geo_idx, geo_dist)
        self._activate_graph(prepared_graph, device=device)

    def prepare_sample(self, sample: dict, device: torch.device | None = None) -> None:
        geo_idx  = sample.get("geo_ordered_neighbors_idx")
        geo_dist = sample.get("geo_ordered_neighbors_dist")

        if geo_idx is None or geo_dist is None:
            raise ValueError(
                "GraphAttentionPooler requires sample['geo_ordered_neighbors_idx'] "
                "and sample['geo_ordered_neighbors_dist']."
            )

        target_device = device or geo_idx.device
        sample_id     = sample.get("sample_id")

        if sample_id is not None:
            self.register_graph(sample_id, geo_idx, geo_dist)
            self.set_active_graph(sample_id, device=target_device)
            return

        self.prepare_graph(geo_idx, geo_dist, device=target_device)

    def set_active_graph(self, sample_id: Hashable, device: torch.device) -> None:
        if sample_id not in self.graph_cache_cpu:
            raise KeyError(f"Graph for sample_id={sample_id} is not registered.")

        self.active_sample_id = sample_id
        self._activate_graph(self.graph_cache_cpu[sample_id], device=device)

    def clear_active_graph(self) -> None:
        self.active_sample_id = None
        self.active_device    = None
        self.active_graph     = None

    def clear_context(self) -> None:
        self.clear_active_graph()

    def forward(
        self,
        input: torch.Tensor,
        input_to_pool: torch.Tensor | None = None,
        mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT,
    ):
        if input.ndim == 1:
            input = input.unsqueeze(1)

        if input.ndim != 2:
            raise ValueError(
                f"GraphAttentionPooler expected input shape (N,) or (N,D), got {tuple(input.shape)}."
            )

        if input.shape[1] != self.input_dim:
            raise ValueError(
                f"GraphAttentionPooler expected input_dim={self.input_dim}, got {input.shape[1]}."
            )

        if self.active_graph is None:
            raise RuntimeError(
                "No active graph set. Call prepare_sample(), prepare_graph(), or set_active_graph() before forward()."
            )

        if input.device != self.active_device:
            raise RuntimeError(
                f"GraphAttentionPooler received input on {input.device}, "
                f"but the active graph is on {self.active_device}."
            )

        n_instances = input.shape[0]

        if n_instances == 0:
            pooled = input.new_zeros((self.input_dim,))
            if self.return_attention:
                return pooled, input.new_empty((0,))
            return pooled, None

        if n_instances == 1:
            attention = input.new_ones((1,))
            pooled    = input.squeeze(0)
            if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
                if input_to_pool.ndim == 1:
                    input_to_pool = input_to_pool.unsqueeze(1)
                if input_to_pool.ndim != 2 or input_to_pool.shape[0] != 1:
                    raise ValueError(
                        f"input_to_pool must have shape (1, D) for single-instance bags, got {tuple(input_to_pool.shape)}."
                    )
                pooled = input_to_pool.squeeze(0)
            if self.return_attention:
                return pooled, attention
            return pooled, None

        edge_index = self.active_graph["edge_index"]
        edge_attr  = self.active_graph["edge_attr"]

        if edge_index.numel() > 0:
            max_index = int(edge_index.max().item())
            if max_index >= n_instances:
                raise ValueError(
                    f"GraphAttentionPooler received graph nodes up to index {max_index}, "
                    f"but input only contains {n_instances} instances."
                )

        x = input
        for conv in self.gnn_layers:
            if edge_attr is None:
                x = conv(x, edge_index)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
            x = self.dropout(x)

        att_scores = self.att_mlp(x).squeeze(-1)
        attention  = F.softmax(att_scores, dim=0)
        pooled_input = input_to_pool if (mode == self.PoolerMode.ATTENTION and input_to_pool is not None) else input
        if pooled_input.ndim == 1:
            pooled_input = pooled_input.unsqueeze(1)
        if pooled_input.ndim != 2:
            raise ValueError(
                f"input_to_pool must have shape (N, D), got {tuple(pooled_input.shape)}."
            )
        if pooled_input.shape[0] != n_instances:
            raise ValueError(
                f"input_to_pool must have {n_instances} instances, got {pooled_input.shape[0]}."
            )
        pooled = torch.sum(attention.unsqueeze(1) * pooled_input, dim=0)

        if self.return_attention:
            return pooled, attention
        return pooled, None

    def _build_prepared_graph(self, geo_idx: torch.Tensor, geo_dist: torch.Tensor) -> dict[str, torch.Tensor | None]:
        geo_idx_cpu  = geo_idx.detach().to("cpu")
        geo_dist_cpu = geo_dist.detach().to("cpu")

        edge_index, edge_dist = self._build_graph_from_geodesic(geo_idx_cpu, geo_dist_cpu)
        edge_attr = self._encode_edge_distances(edge_dist) if self.use_edge_attr else None

        return {
            "edge_index": edge_index.cpu(),
            "edge_attr": edge_attr.cpu() if edge_attr is not None else None,
        }

    def _activate_graph(self, prepared_graph: dict[str, torch.Tensor | None], device: torch.device) -> None:
        self.active_device = device
        self.active_graph  = {
            "edge_index": prepared_graph["edge_index"].to(device, non_blocking=True),
            "edge_attr": prepared_graph["edge_attr"].to(device, non_blocking=True)
            if prepared_graph["edge_attr"] is not None else None,
        }

    def _build_graph_from_geodesic(self, geo_idx: torch.Tensor, geo_dist: torch.Tensor):
        edge_src = []
        edge_dst = []
        edge_d   = []

        n_nodes = geo_idx.shape[0]

        if self.graph_type == "knn":
            k = int(self.threshold)
            if k < 1:
                raise ValueError(f"GraphAttentionPooler expected threshold >= 1 for knn graphs, got {self.threshold}.")

            for node_idx in range(n_nodes):
                neighbors = geo_idx[node_idx]
                distances = geo_dist[node_idx]

                valid     = (neighbors >= 0) & torch.isfinite(distances)
                neighbors = neighbors[valid][:k]
                distances = distances[valid][:k]

                if neighbors.numel() == 0:
                    continue

                src = torch.full((neighbors.numel(),), node_idx, dtype=torch.long, device=geo_idx.device)
                edge_src.append(src)
                edge_dst.append(neighbors.long())
                edge_d.append(distances)

        elif self.graph_type == "geodesic_radius":
            radius = float(self.threshold)

            for node_idx in range(n_nodes):
                neighbors = geo_idx[node_idx]
                distances = geo_dist[node_idx]

                valid     = (neighbors >= 0) & torch.isfinite(distances) & (distances < radius)
                neighbors = neighbors[valid]
                distances = distances[valid]

                if neighbors.numel() == 0:
                    continue

                src = torch.full((neighbors.numel(),), node_idx, dtype=torch.long, device=geo_idx.device)
                edge_src.append(src)
                edge_dst.append(neighbors.long())
                edge_d.append(distances)
        else:
            raise ValueError(f"Unknown graph_type: {self.graph_type}")

        if len(edge_src) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=geo_idx.device)
            edge_dist  = torch.empty((0,), dtype=geo_dist.dtype, device=geo_dist.device)
            return edge_index, edge_dist

        edge_src = torch.cat(edge_src, dim=0)
        edge_dst = torch.cat(edge_dst, dim=0)
        edge_d   = torch.cat(edge_d, dim=0)

        not_self = edge_src != edge_dst
        edge_src = edge_src[not_self]
        edge_dst = edge_dst[not_self]
        edge_d   = edge_d[not_self]

        if self.undirected:
            rev_src  = edge_dst
            rev_dst  = edge_src
            edge_src = torch.cat([edge_src, rev_src], dim=0)
            edge_dst = torch.cat([edge_dst, rev_dst], dim=0)
            edge_d   = torch.cat([edge_d, edge_d], dim=0)

        if self.add_self_loops:
            loops    = torch.arange(n_nodes, device=geo_idx.device, dtype=torch.long)
            edge_src = torch.cat([edge_src, loops], dim=0)
            edge_dst = torch.cat([edge_dst, loops], dim=0)
            edge_d   = torch.cat([edge_d, torch.zeros(n_nodes, dtype=edge_d.dtype, device=edge_d.device)], dim=0)

        edge_index = torch.stack([edge_src, edge_dst], dim=0).contiguous()
        return edge_index, edge_d.contiguous()

    def _encode_edge_distances(self, edge_dist: torch.Tensor):
        if self.distance_encoding == "raw":
            return edge_dist.unsqueeze(1)

        if self.distance_encoding == "inverse":
            encoded = torch.zeros_like(edge_dist)
            valid   = edge_dist > self.eps
            encoded[valid] = 1.0 / (edge_dist[valid] + self.eps)
            return encoded.unsqueeze(1)

        if self.distance_encoding == "rbf":
            if edge_dist.numel() == 0:
                return edge_dist.new_empty((0, self.rbf_kernels))

            d_min = edge_dist.min()
            d_max = edge_dist.max()
            if torch.isclose(d_min, d_max):
                d_max = d_min + 1.0

            centers = torch.linspace(
                d_min.item(), d_max.item(), self.rbf_kernels,
                device=edge_dist.device, dtype=edge_dist.dtype
            )
            width = (centers[1] - centers[0]).clamp_min(self.eps) if self.rbf_kernels > 1 else edge_dist.new_tensor(1.0)
            return torch.exp(-((edge_dist.unsqueeze(1) - centers.unsqueeze(0)) ** 2) / (2.0 * width ** 2))

        raise ValueError(f"Unknown distance_encoding: {self.distance_encoding}")
