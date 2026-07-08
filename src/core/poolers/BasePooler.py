import torch
import torch.nn as nn

from enum import Enum, auto
from abc import ABC, abstractmethod

class BasePooler(ABC, nn.Module):
    class PoolerMode(Enum):
        DIRECT    = auto()
        ATTENTION = auto()

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, input: torch.Tensor, input_to_pool: torch.Tensor | None = None, mode: PoolerMode = PoolerMode.DIRECT) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def check_inputs(self, input: torch.Tensor, input_to_pool: torch.Tensor | None):
        if input.ndim == 1:
            input = input.unsqueeze(1)  # (N,) -> (N,1)

        if input_to_pool is not None and input_to_pool.ndim == 1:
            input_to_pool = input_to_pool.unsqueeze(1)  # (N,) -> (N,1)

        if input.ndim != 2:
            raise ValueError(
                f"AttentionPooler expected input of shape (N_instances, D), got {tuple(input.shape)}"
            )

        expected_dim = getattr(self, "input_dim", None)
        if expected_dim is not None and input.shape[1] != expected_dim:
            raise ValueError(
                f"AttentionPooler expected input_dim={expected_dim}, got {input.shape[1]}"
            )
        
        if input_to_pool is not None and input_to_pool.shape[0] != input.shape[0]:
            raise ValueError(
                f"input_to_pool must have the same number of instances as input. "
                f"Got {input_to_pool.shape[0]} and {input.shape[0]} respectively."
            )
        
        return input, input_to_pool


PoolerMode = BasePooler.PoolerMode
