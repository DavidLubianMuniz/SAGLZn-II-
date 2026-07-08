import torch
import torch.nn as nn

from core.poolers.BasePooler import BasePooler

class LSEPooler(BasePooler):
    def __init__(self, init_temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(init_temperature))

    def forward(self, input: torch.Tensor, input_to_pool: torch.Tensor | None = None, mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT) -> torch.Tensor:
        """
        Input shape:  (N_instances, D)
        Output shape: (D,). Generalized mean over instances
        """

        input, input_to_pool = self.check_inputs(input, input_to_pool)

        temp = torch.clamp(self.temperature, min=1e-3, max=10.0)

        if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
            raise NotImplementedError("Attention mode is not implemented for LSEPooler.")

        return (1 / temp) * torch.logsumexp(temp * input, dim=0), None