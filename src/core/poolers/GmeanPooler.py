import torch
import torch.nn as nn

from core.poolers.BasePooler import BasePooler

class GMeanPooler(BasePooler):
    def __init__(self, init_p: float = 4.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(init_p))

    def forward(self, input: torch.Tensor, input_to_pool: torch.Tensor | None = None, mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT) -> torch.Tensor:
        """
        Input shape:  (N_instances, D)
        Output shape: (D,). Generalized mean over instances
        """
                
        input, input_to_pool = self.check_inputs(input, input_to_pool)

        p = torch.clamp(self.p, min=1e-3)
        clamped = torch.clamp(input, min=1e-6)

        if mode == self.PoolerMode.ATTENTION:
            raise NotImplementedError("Attention mode is not implemented for GMeanPooler.")

        return (clamped ** p).mean(dim=0) ** (1 / p), None