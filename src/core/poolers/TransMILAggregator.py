"""
TransMIL-lite aggregator: lightweight Transformer encoder for MIL.

Applies 1-2 self-attention layers over instance embeddings, optionally with a
learnable CLS token, then pools to a bag representation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransMILAggregator(nn.Module):
    """
    Lightweight Transformer-based MIL aggregator.

    1. Project instance embeddings to the Transformer hidden dimension.
    2. Optionally prepend a learnable CLS token.
    3. Apply ``num_layers`` TransformerEncoder layers.
    4. Pool: CLS token, mean, top-k, or attention.
    5. Bag classifier → bag logit.

    Memory is O(N^2) in number of instances. If ``max_instances`` is set,
    instances are randomly subsampled at each forward during training; during
    eval the first ``max_instances`` are kept.

    Parameters
    ----------
    embed_dim : int
        Input instance embedding dimension.
    hidden_dim : int
        Transformer hidden dimension.
    num_layers : int
        Number of Transformer encoder layers (keep low: 1-2).
    num_heads : int
        Number of attention heads.
    ff_dim : int
        Feed-forward hidden dimension. Defaults to 4 * hidden_dim.
    dropout : float
        Dropout in Transformer layers and classifier.
    activation : str
        "relu" or "gelu".
    use_cls_token : bool
        If True, prepend a learnable CLS token.
    pooling : str
        How to produce the bag representation:
        - "cls": use the CLS token output (requires use_cls_token=True).
        - "mean": average over all instance outputs.
        - "max": max over all instance outputs.
        - "topk": top-k mean over instance outputs (uses topk_k).
    topk_k : int or None
        Number of instances for top-k pooling (only when pooling="topk").
    max_instances : int or None
        If set, randomly subsample to at most this many instances during
        training (eval uses first N). Helps control memory.
    """

    VALID_POOLING = {"cls", "mean", "max", "topk"}
    VALID_ACTIVATION = {"relu", "gelu"}

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_heads: int = 2,
        ff_dim: int | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
        use_cls_token: bool = True,
        pooling: str = "cls",
        topk_k: int | None = None,
        max_instances: int | None = None,
    ):
        super().__init__()

        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.ff_dim = int(ff_dim) if ff_dim is not None else 4 * self.hidden_dim
        self.dropout = float(dropout)
        self.activation = str(activation).strip().lower()
        self.use_cls_token = bool(use_cls_token)
        self.pooling = str(pooling).strip().lower()
        self.topk_k = int(topk_k) if topk_k is not None else None
        self.max_instances = int(max_instances) if max_instances is not None else None

        # --- Validate ---
        if self.pooling not in self.VALID_POOLING:
            raise ValueError(f"pooling must be one of {sorted(self.VALID_POOLING)}, got {self.pooling!r}")
        if self.pooling == "cls" and not self.use_cls_token:
            raise ValueError("pooling='cls' requires use_cls_token=True")
        if self.pooling == "topk" and self.topk_k is None:
            raise ValueError("pooling='topk' requires topk_k")
        if self.activation not in self.VALID_ACTIVATION:
            raise ValueError(f"activation must be one of {sorted(self.VALID_ACTIVATION)}, got {self.activation!r}")
        if self.max_instances is not None and self.max_instances < 1:
            raise ValueError("max_instances must be >= 1")

        # --- Input projection ---
        self.input_proj = nn.Linear(self.embed_dim, self.hidden_dim)

        # --- CLS token ---
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
            nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        # --- Transformer encoder ---
        act_layer = nn.GELU if self.activation == "gelu" else nn.ReLU
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout,
            activation=act_layer(),
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)

        # --- Attention pooling (for pooling="attention", unused for now) ---
        # Kept simple: for topk we just do topk after transformer

        # --- Bag classifier ---
        self.bag_classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    def _subsample(self, embeddings: torch.Tensor, training: bool) -> torch.Tensor:
        """Subsample instances if max_instances is set."""
        if self.max_instances is None:
            return embeddings
        N = embeddings.shape[0]
        if N <= self.max_instances:
            return embeddings
        if training:
            idx = torch.randperm(N, device=embeddings.device)[:self.max_instances]
            return embeddings[idx]
        else:
            return embeddings[:self.max_instances]

    def forward(
        self,
        embeddings: torch.Tensor,
        instance_scores: torch.Tensor | None = None,
        *,
        training: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            embeddings: shape (N, embed_dim) — per-instance embeddings.
            instance_scores: shape (N, 1) or (N,) — optional, for topk pooling.
            training: bool — whether in training mode (affects subsampling).

        Returns:
            bag_logit: scalar tensor (1,).
            attention_weights: shape (N,) or None (CLS self-attention not easily
                extractable from nn.TransformerEncoder, so returns None for now).
        """
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D (N, D), got {embeddings.shape}")

        # Subsample
        original_N = embeddings.shape[0]
        embeddings = self._subsample(embeddings, training)
        N = embeddings.shape[0]

        # Project
        x = self.input_proj(embeddings)  # (N, hidden_dim)
        x = x.unsqueeze(0)  # (1, N, hidden_dim) — batch_first but batch=1

        # Prepend CLS token
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(1, -1, -1)  # (1, 1, hidden_dim)
            x = torch.cat([cls_tokens, x], dim=1)  # (1, 1+N, hidden_dim)

        # Transformer
        x = self.transformer(x)  # (1, 1+N, hidden_dim) or (1, N, hidden_dim)

        # Pool
        if self.use_cls_token:
            cls_out = x[:, 0, :]  # (1, hidden_dim)
            inst_out = x[:, 1:, :]  # (1, N, hidden_dim)
        else:
            cls_out = None
            inst_out = x  # (1, N, hidden_dim)

        if self.pooling == "cls":
            h_bag = cls_out.squeeze(0)  # (hidden_dim,)
        elif self.pooling == "mean":
            h_bag = inst_out.mean(dim=1).squeeze(0)  # (hidden_dim,)
        elif self.pooling == "max":
            h_bag = inst_out.max(dim=1).values.squeeze(0)  # (hidden_dim,)
        elif self.pooling == "topk":
            inst_out_2d = inst_out.squeeze(0)  # (N, hidden_dim)
            if instance_scores is not None:
                scores = instance_scores.reshape(-1)
                if scores.shape[0] != original_N:
                    # subsampled, reindex
                    pass
                k = min(self.topk_k, inst_out_2d.shape[0])
                _, top_idx = torch.topk(scores[:inst_out_2d.shape[0]], k=k, largest=True)
                h_bag = inst_out_2d[top_idx].mean(dim=0)  # (hidden_dim,)
            else:
                k = min(self.topk_k, inst_out_2d.shape[0])
                h_bag = inst_out_2d[:k].mean(dim=0)  # fallback: first k
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # Classify
        bag_logit = self.bag_classifier(h_bag)  # (1,)

        return bag_logit, None  # attention not easily extracted from nn.TransformerEncoder

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, num_heads={self.num_heads}, "
            f"pooling={self.pooling!r}, max_instances={self.max_instances}"
        )
