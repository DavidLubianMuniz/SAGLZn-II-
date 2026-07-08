from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class PairwiseFeatureInteractions(nn.Module):
    """
    Expand the feature axis with pairwise products.

    Given F features [x_1, ..., x_F], the output is one of:

    - ``mode="concat"`` (default):
        [x_1, ..., x_F, x_1·x_2, x_1·x_3, ..., x_{F-1}·x_F]
        shape changes from (..., F) → (..., F + C(F,2))

    - ``mode="only"``:
        [x_1·x_2, x_1·x_3, ..., x_{F-1}·x_F]
        shape changes from (..., F) → (..., C(F,2))

    - ``mode="replace"``:
        same as "only" (provided for API consistency)

    This module is designed to be placed **before** `AbstractFeatureMixer` so
    the mixer learns abstractions over the enriched feature set.

    With F=5 (masif_base), this adds C(5,2) = 10 pairwise terms for a total of
    15 features in concat mode.
    """

    VALID_MODES = {"concat", "only", "replace"}

    def __init__(self, in_features: int, mode: str = "concat"):
        super().__init__()

        if int(in_features) < 2:
            raise ValueError("PairwiseFeatureInteractions requires at least 2 input features.")

        self.in_features = int(in_features)
        self.mode = str(mode).strip().lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(self.VALID_MODES)}, got {self.mode!r}")

        n_pairs = self.in_features * (self.in_features - 1) // 2
        self.n_pairs = int(n_pairs)

        # Precompute (i, j) index pairs for faster forward
        pairs = []
        for i in range(self.in_features):
            for j in range(i + 1, self.in_features):
                pairs.append((i, j))
        self.register_buffer("_pairs", torch.tensor(pairs, dtype=torch.long), persistent=False)

    @property
    def output_features(self) -> int:
        if self.mode == "concat":
            return self.in_features + self.n_pairs
        return self.n_pairs

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"n_pairs={self.n_pairs}, "
            f"mode={self.mode!r}, "
            f"output_features={self.output_features}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor of shape (..., F)

        Returns:
            tensor of shape (..., output_features)
        """
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"PairwiseFeatureInteractions expected last dim {self.in_features}, "
                f"got {x.shape[-1]}"
            )

        i_idx = self._pairs[:, 0]
        j_idx = self._pairs[:, 1]

        pairwise = x[..., i_idx] * x[..., j_idx]  # (..., n_pairs)

        if self.mode == "concat":
            return torch.cat([x, pairwise], dim=-1)
        return pairwise

    def get_pair_names(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        """Return a list of names for the output feature axis."""
        if feature_names is None:
            names = [f"f{i}" for i in range(self.in_features)]
        else:
            names = list(feature_names)
            if len(names) != self.in_features:
                raise ValueError(
                    f"feature_names must have length {self.in_features}, got {len(names)}"
                )

        pair_names = [f"{names[i]}*{names[j]}" for i, j in self._pairs.tolist()]

        if self.mode == "concat":
            return names + pair_names
        return pair_names

    def inspect(self, feature_names: list[str] | None = None) -> dict[str, Any]:
        return {
            "in_features": self.in_features,
            "n_pairs": self.n_pairs,
            "output_features": self.output_features,
            "mode": self.mode,
            "pairs": self.get_pair_names(feature_names),
        }
