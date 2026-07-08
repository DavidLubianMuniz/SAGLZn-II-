"""
DSMIL-like aggregator: critical-instance attention.

Given instance embeddings and instance scores, selects the instance with the
highest score as the "critical instance", then builds a bag representation by
comparing every instance to that critical instance via learnable similarity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSMILAggregator(nn.Module):
    """
    DSMIL-inspired critical-instance attention aggregator.

    1. Select critical instance  m = argmax_i s_i
    2. Obtain h_m = h[m]
    3. Compute similarity  a_i = softmax( sim(h_i, h_m) / sqrt(d) )
    4. Build bag representation  h_bag = sum_i a_i * V(h_i)
    5. Classify  h_bag → bag_logit

    Parameters
    ----------
    embed_dim : int
        Dimensionality of instance embeddings (h_i).
    hidden_dim : int
        Hidden dimensionality for Q/K/V projections (if projection_dim is None).
    projection_dim : int or None
        If set, Q/K/V are projected to this dimension. If None, projection_dim = hidden_dim.
    similarity : str
        "dot" : scaled dot-product q·k / sqrt(d)
        "cosine" : cosine similarity (L2-normalised dot product)
    dropout : float
        Dropout on the bag classifier.
    """

    VALID_SIMILARITY = {"dot", "cosine"}

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 128,
        projection_dim: int | None = None,
        similarity: str = "dot",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.projection_dim = int(projection_dim) if projection_dim is not None else self.hidden_dim
        self.similarity = str(similarity).strip().lower()

        if self.similarity not in self.VALID_SIMILARITY:
            raise ValueError(f"similarity must be one of {sorted(self.VALID_SIMILARITY)}, got {self.similarity!r}")

        # Q projection for critical instance
        self.Wq = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.projection_dim),
        )
        # K projection for all instances
        self.Wk = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.projection_dim),
        )
        # V projection for all instances (value used in weighted sum)
        self.Wv = nn.Sequential(
            nn.Linear(self.embed_dim, self.hidden_dim),
            nn.ReLU(),
        )

        # Bag classifier: h_bag → bag_logit
        self.bag_classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        instance_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: shape (N, embed_dim) — per-instance embeddings.
            instance_scores: shape (N, 1) or (N,) — per-instance scores/logits.

        Returns:
            bag_logit: scalar tensor (1,) — bag-level logit.
            attention_weights: shape (N,) — aggregation weights a_i.
        """
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D (N, D), got {embeddings.shape}")
        N, D = embeddings.shape

        if D != self.embed_dim:
            raise ValueError(f"embed_dim mismatch: expected {self.embed_dim}, got {D}")

        scores = instance_scores.reshape(-1)

        # 1) Critical instance
        critical_idx = torch.argmax(scores)  # scalar
        h_critical = embeddings[critical_idx]  # (D,)

        # 2) Q/K/V projections
        q = self.Wq(h_critical)  # (proj_dim,)
        k = self.Wk(embeddings)  # (N, proj_dim)
        v = self.Wv(embeddings)  # (N, hidden_dim)

        # 3) Similarity
        if self.similarity == "cosine":
            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)
        sim = (q * k).sum(dim=-1)  # (N,)
        sim = sim / (self.projection_dim ** 0.5)

        # 4) Attention weights (for use by bag aggregation)
        attention = torch.softmax(sim, dim=0)  # (N,)

        # 5) Bag representation
        h_bag = (attention.unsqueeze(-1) * v).sum(dim=0)  # (hidden_dim,)

        # 6) Bag classifier
        bag_logit = self.bag_classifier(h_bag)  # (1,)

        return bag_logit, attention

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, hidden_dim={self.hidden_dim}, "
            f"projection_dim={self.projection_dim}, similarity={self.similarity!r}"
        )
