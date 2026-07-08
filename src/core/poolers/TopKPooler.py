import math

import torch

from core.poolers.BasePooler import BasePooler


class TopKPooler(BasePooler):
    """
    Mean over the top-scoring instance scores.

    This is a softer alternative to max pooling: it keeps the strongest patch
    evidence, but avoids making the bag prediction depend on a single patch.
    In the current MIL models it is normally used in DIRECT mode over
    instance logits. Ranking logits is equivalent to ranking probabilities
    because sigmoid is monotonic.

    Backward compatibility:
    - ``TopKPooler(k=20)`` keeps the old fixed-k behavior.
    - ``topk_k`` is accepted as an alias for ``k``.

    Ratio mode computes k per bag/protein as ``ceil(topk_ratio * n_valid)``.
    If a mask is provided, padded entries are excluded before top-k selection.
    """

    VALID_MODES = {"fixed", "ratio"}

    def __init__(
        self,
        k: int | None = 3,
        *,
        mode: str | None = None,
        ratio: float | None = None,
        min_k: int = 1,
        max_k: int | None = None,
        topk_mode: str | None = None,
        topk_k: int | None = None,
        topk_ratio: float | None = None,
        topk_min_k: int | None = None,
        topk_max_k: int | None = None,
    ):
        super().__init__()

        raw_mode         = topk_mode if topk_mode is not None else (mode or "fixed")
        raw_k            = topk_k if topk_k is not None else k
        raw_ratio        = topk_ratio if topk_ratio is not None else ratio
        raw_min_k        = topk_min_k if topk_min_k is not None else min_k
        raw_max_k        = topk_max_k if topk_max_k is not None else max_k
        self.topk_mode   = str(raw_mode).strip().lower()
        self.topk_k      = int(raw_k) if raw_k is not None else None
        self.topk_ratio  = float(raw_ratio) if raw_ratio is not None else None
        self.topk_min_k  = int(raw_min_k)
        self.topk_max_k  = int(raw_max_k) if raw_max_k is not None else None

        self._validate_parameters()
        self.reset_observed_stats()

    @property
    def k(self) -> int | None:
        """Compatibility alias used by older code/tests."""
        return self.topk_k

    def _validate_parameters(self) -> None:
        if self.topk_mode not in self.VALID_MODES:
            raise ValueError(
                f"TopKPooler expected topk_mode to be one of {sorted(self.VALID_MODES)}, "
                f"got {self.topk_mode!r}."
            )
        if self.topk_min_k < 1:
            raise ValueError(f"TopKPooler expected topk_min_k >= 1, got {self.topk_min_k}.")
        if self.topk_max_k is not None and self.topk_max_k < self.topk_min_k:
            raise ValueError(
                f"TopKPooler expected topk_max_k >= topk_min_k, got "
                f"{self.topk_max_k} < {self.topk_min_k}."
            )
        if self.topk_mode == "fixed":
            if self.topk_k is None or self.topk_k < 1:
                raise ValueError(f"TopKPooler fixed mode requires topk_k >= 1, got {self.topk_k}.")
        if self.topk_ratio is not None and not (0.0 < self.topk_ratio <= 1.0):
            raise ValueError(f"TopKPooler expected topk_ratio in (0, 1], got {self.topk_ratio}.")
        if self.topk_mode == "ratio":
            if self.topk_ratio is None:
                raise ValueError(
                    f"TopKPooler ratio mode requires topk_ratio in (0, 1], got {self.topk_ratio}."
                )

    def reset_observed_stats(self) -> None:
        self._observed_k_eff_count = 0
        self._observed_k_eff_sum = 0
        self._observed_k_eff_min = None
        self._observed_k_eff_max = None

    def _record_observed_k(self, k_eff: int) -> None:
        self._observed_k_eff_count += 1
        self._observed_k_eff_sum += int(k_eff)
        self._observed_k_eff_min = (
            int(k_eff) if self._observed_k_eff_min is None else min(self._observed_k_eff_min, int(k_eff))
        )
        self._observed_k_eff_max = (
            int(k_eff) if self._observed_k_eff_max is None else max(self._observed_k_eff_max, int(k_eff))
        )

    def get_observed_stats(self) -> dict:
        if self._observed_k_eff_count == 0:
            return {}
        return {
            "observed_k_eff_mean": self._observed_k_eff_sum / self._observed_k_eff_count,
            "observed_k_eff_min": self._observed_k_eff_min,
            "observed_k_eff_max": self._observed_k_eff_max,
            "observed_k_eff_count": self._observed_k_eff_count,
        }

    def effective_k(self, n_instances: int) -> int:
        n = int(n_instances)
        if n <= 0:
            raise ValueError("TopKPooler received a bag with 0 valid patches.")

        if self.topk_mode == "fixed":
            k_eff = int(self.topk_k)
        else:
            k_eff = int(math.ceil(float(self.topk_ratio) * n))

        k_eff = max(self.topk_min_k, k_eff)
        if self.topk_max_k is not None:
            k_eff = min(self.topk_max_k, k_eff)
        return min(k_eff, n)

    def _apply_mask(
        self,
        input: torch.Tensor,
        input_to_pool: torch.Tensor | None,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if mask is None:
            return input, input_to_pool

        if mask.ndim != 1:
            mask = mask.reshape(-1)
        if mask.shape[0] != input.shape[0]:
            raise ValueError(
                f"TopKPooler mask must have one value per instance. "
                f"Got mask={tuple(mask.shape)} and input={tuple(input.shape)}."
            )

        valid_mask = mask.to(device=input.device, dtype=torch.bool)
        input = input[valid_mask]
        if input_to_pool is not None:
            input_to_pool = input_to_pool[valid_mask]
        return input, input_to_pool

    def forward(
        self,
        input: torch.Tensor,
        input_to_pool: torch.Tensor | None = None,
        mode: BasePooler.PoolerMode = BasePooler.PoolerMode.DIRECT,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        input, input_to_pool = self.check_inputs(input, input_to_pool)
        input, input_to_pool = self._apply_mask(input, input_to_pool, mask)

        if mode == self.PoolerMode.ATTENTION and input_to_pool is not None:
            raise NotImplementedError("Attention mode is not implemented for TopKPooler.")

        n_instances = input.shape[0]
        if n_instances == 0:
            raise ValueError("TopKPooler received a bag with 0 valid patches.")

        k = self.effective_k(n_instances)
        self._record_observed_k(k)
        topk_values = torch.topk(input, k=k, dim=0).values
        return topk_values.mean(dim=0), None

    def extra_repr(self) -> str:
        return (
            f"topk_mode={self.topk_mode!r}, topk_k={self.topk_k}, "
            f"topk_ratio={self.topk_ratio}, topk_min_k={self.topk_min_k}, "
            f"topk_max_k={self.topk_max_k}"
        )
