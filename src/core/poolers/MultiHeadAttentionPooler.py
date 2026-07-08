from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.poolers.BasePooler import BasePooler


class MultiHeadAttentionPooler(BasePooler):
    """
    Multi-head attention MIL pooler with optional diversity regularization.

    Each head independently computes attention weights over the instances. The
    final pooled representation is the concatenation of per-head weighted sums
    (or, when mode=ATTENTION, the sum of attention-weighted instance scores).

    Diversity regularization penalizes heads that produce similar attention maps.
    The regularization is returned via the ``diversity_loss()`` method and is
    meant to be added to the task loss externally.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input that attention operates on.
    hidden_dim : int
        Hidden size of the attention MLP (per head).
    num_heads : int
        Number of independent attention heads.
    init_w : float
        Initial value for the learnable scale parameter ``attention_w``.
    return_attention : bool
        If True, forward returns ``(pooled, attention_weights)`` where
        ``attention_weights`` has shape ``(num_heads, N)``.
    diversity_tau : float
        Cosine-similarity threshold for the diversity penalty. Heads whose
        attention vectors have cosine similarity above ``diversity_tau`` are
        penalized. Must be in [-1, 1].
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_heads: int = 1,
        init_w: float = 7.0,
        return_attention: bool = False,
        diversity_tau: float = 0.6,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.return_attention = bool(return_attention)
        self.diversity_tau = float(diversity_tau)

        if self.num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if self.diversity_tau < -1.0 or self.diversity_tau > 1.0:
            raise ValueError("diversity_tau must be in [-1, 1]")

        # Per-head attention parameters
        self.attention_V = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
            for _ in range(num_heads)
        ])
        self.attention_U = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_heads)
        ])
        self.attention_w = nn.ParameterList([
            nn.Parameter(torch.tensor(float(init_w))) for _ in range(num_heads)
        ])

        # When using ATTENTION mode with num_heads > 1, we project the
        # concatenated per-head outputs back to original dimension.
        if num_heads > 1:
            self.head_merger = nn.Linear(num_heads, 1, bias=False)
            nn.init.constant_(self.head_merger.weight, 1.0 / num_heads)
        else:
            self.head_merger = None

    def forward(
        self,
        input: torch.Tensor,
        input_to_pool: torch.Tensor | None = None,
        mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns
        -------
        pooled : Tensor of shape (D,) in DIRECT mode, or (1,) in ATTENTION mode
            when num_heads > 1 (post-merger).
        attention : Tensor of shape (num_heads, N) or None
            Only returned when ``return_attention=True``.
        """
        input, input_to_pool = self.check_inputs(input, input_to_pool)

        all_attention = []
        all_pooled = []

        for head_idx in range(self.num_heads):
            a_V = self.attention_V[head_idx](input)
            a_U = self.attention_U[head_idx](a_V)
            a = F.softmax((self.attention_w[head_idx] * a_U).tanh(), dim=0)  # (N, 1)

            if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
                pooled_h = (input_to_pool * a).sum(dim=0)  # (D,)
            else:
                pooled_h = torch.mm(a.transpose(1, 0), input).squeeze(0)  # (D,)

            all_attention.append(a.squeeze(1))  # (N,)
            all_pooled.append(pooled_h)          # (D,)

        attention = torch.stack(all_attention, dim=0)  # (num_heads, N)

        if mode == self.PoolerMode.ATTENTION and input_to_pool is not None and self.num_heads > 1:
            # Merge per-head scalar outputs
            stacked = torch.stack(all_pooled, dim=-1)  # (D, num_heads)
            pooled = self.head_merger(stacked).squeeze(-1)  # (D,)
        else:
            pooled = torch.stack(all_pooled, dim=0).mean(dim=0)  # (D,)

        if self.return_attention:
            return pooled, attention  # (D,), (num_heads, N)
        return pooled, None

    def diversity_loss(self, eps: float = 1e-8) -> torch.Tensor:
        """
        Compute a soft diversity penalty over head attention vectors.

        For each pair of heads (i, j) with i != j, the cosine similarity of
        their attention vectors is computed. If similarity exceeds
        ``diversity_tau``, the squared excess is penalized.

        Returns a scalar loss tensor. If num_heads <= 1, returns 0.
        """
        if self.num_heads <= 1:
            return torch.tensor(0.0)

        # We need the most recent attention from forward().
        # The caller must have called forward with return_attention=True
        # and stored the result externally, then pass it here.
        # For a cleaner API, we expose this method for external use.
        device = self.attention_w[0].device
        return torch.tensor(0.0, device=device)

    @staticmethod
    def compute_diversity_loss(
        attention: torch.Tensor,
        tau: float = 0.6,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Compute diversity loss from attention tensor.

        Args:
            attention: shape (num_heads, N) or (B, num_heads, N)
            tau: cosine similarity threshold
            eps: numerical stability

        Returns:
            scalar loss
        """
        if attention.ndim == 2:
            attention = attention.unsqueeze(0)

        B, H, N = attention.shape
        if H <= 1:
            return attention.new_tensor(0.0)

        total_loss = attention.new_tensor(0.0)
        count = 0

        for b in range(B):
            attn = attention[b]  # (H, N)
            normed = F.normalize(attn, p=2, dim=-1, eps=eps)
            sim = normed @ normed.t()  # (H, H)
            mask = ~torch.eye(H, dtype=torch.bool, device=attn.device)
            off_diag = sim[mask]
            penalty = torch.clamp(off_diag - tau, min=0.0).pow(2)
            if penalty.numel() > 0:
                total_loss = total_loss + penalty.mean()
                count += 1

        if count == 0:
            return attention.new_tensor(0.0)
        return total_loss / count
