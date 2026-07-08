import torch
import torch.nn as nn
import torch.nn.functional as F

from core.poolers.BasePooler import BasePooler

class AttentionPooler(BasePooler):
    def __init__(self, init_w: float = 7.0, hidden_dim: int = 64, input_dim: int = 1, return_attention: bool = False):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.return_attention = return_attention

        self.attention_V = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh()
        )
        self.attention_U = nn.Linear(hidden_dim, 1)
        self.attention_w = nn.Parameter(torch.tensor(float(init_w)))

    def forward(self, input: torch.Tensor, input_to_pool: torch.Tensor | None = None, mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT) -> torch.Tensor:
        """
        Input shape:
            (N_instances, D) or (N_instances,)
        Output shape:
            (D,)
        """

        input, input_to_pool = self.check_inputs(input, input_to_pool)

        a_V = self.attention_V(input)
        a_U = self.attention_U(a_V)
        a = F.softmax((self.attention_w * a_U).tanh(), dim=0) # (N, 1)

        pooled = torch.mm(a.transpose(1, 0), input).squeeze(0)  # (N, D) -> (D,)

        if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
            pooled = input_to_pool * a  # (N, D) * (N, 1) -> (N, D)
            pooled = pooled.sum(dim=0)  # (N, D) -> (D,)

        if self.return_attention:
            return pooled, a.squeeze(1)  # (D,), (N, 1) -> (N,)
        
        return pooled, None  # (D,), None
