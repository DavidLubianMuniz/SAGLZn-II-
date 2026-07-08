import torch

from core.poolers.BasePooler import BasePooler

class MaxPooler(BasePooler):
    def forward(self, input: torch.Tensor, input_to_pool: torch.Tensor | None = None, mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT) -> torch.Tensor:
        """
        Input shape:  (N_instances, D)
        Output shape: (D,). Max over instances
        """
        input, input_to_pool = self.check_inputs(input, input_to_pool)

        if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
            raise NotImplementedError("Attention mode is not implemented for MaxPooler.")

        return input.max(dim=0)[0], None