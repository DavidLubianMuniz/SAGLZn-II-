from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class AbstractFeatureMixer(nn.Module):
    """
    Learn sparse, interpretable abstract features from the original feature axis.

    Input tensors may have any leading dimensions as long as the last dimension is
    the feature dimension. For example, both (N, F) and (N, V, F) are accepted.
    """

    VALID_MODES = {"replace", "concat"}
    VALID_NORMS = {"softmax", "entmax15", "sparsemax"}

    def __init__(
        self,
        in_features: int,
        n_abstract_features: int,
        mode: str = "concat",
        norm: str = "softmax",
        temperature: float = 1.0,
        use_gates: bool = True,
        gate_l1: float = 1e-4,
        entropy_reg: float = 1e-3,
        diversity_reg: float = 1e-3,
        diversity_tau: float = 0.6,
        eps: float = 1e-8,
    ):
        super().__init__()

        self.in_features = int(in_features)
        self.n_abstract_features = int(n_abstract_features)
        self.mode = str(mode).strip().lower()
        self.norm = str(norm).strip().lower()
        self.temperature = float(temperature)
        self.use_gates = bool(use_gates)
        self.gate_l1 = float(gate_l1)
        self.entropy_reg = float(entropy_reg)
        self.diversity_reg = float(diversity_reg)
        self.diversity_tau = float(diversity_tau)
        self.eps = float(eps)

        self._validate_init()

        self.mix_logits = nn.Parameter(torch.empty(self.n_abstract_features, self.in_features))
        nn.init.normal_(self.mix_logits, mean=0.0, std=0.01)

        if self.use_gates:
            self.gate_logits = nn.Parameter(torch.full((self.n_abstract_features,), 2.0))
        else:
            self.register_parameter("gate_logits", None)

        self._norm_fn = self._resolve_sparse_norm()
        self.resolved_norm = self.norm if self._norm_fn is not None or self.norm == "softmax" else "softmax"

    @property
    def output_features(self) -> int:
        if self.mode == "replace":
            return self.n_abstract_features
        return self.in_features + self.n_abstract_features

    def _validate_init(self) -> None:
        if self.in_features < 1:
            raise ValueError("in_features must be >= 1")
        if self.n_abstract_features < 1:
            raise ValueError("n_abstract_features must be >= 1")
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(self.VALID_MODES)}")
        if self.norm not in self.VALID_NORMS:
            raise ValueError(f"norm must be one of {sorted(self.VALID_NORMS)}")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if self.eps <= 0.0:
            raise ValueError("eps must be > 0")
        for name, value in (
            ("gate_l1", self.gate_l1),
            ("entropy_reg", self.entropy_reg),
            ("diversity_reg", self.diversity_reg),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0")
        if self.diversity_tau < -1.0 or self.diversity_tau > 1.0:
            raise ValueError("diversity_tau must be in [-1, 1]")

    def _resolve_sparse_norm(self):
        if self.norm == "softmax":
            return None

        try:
            from entmax import entmax15, sparsemax
        except ImportError:
            warnings.warn(
                f"abstract_mixer_norm='{self.norm}' requested but the optional "
                "package 'entmax' is not installed. Falling back to softmax.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

        return entmax15 if self.norm == "entmax15" else sparsemax

    def mixing_weights(self) -> torch.Tensor:
        logits = self.mix_logits / self.temperature
        if self.norm == "softmax" or self._norm_fn is None:
            return torch.softmax(logits, dim=-1)
        return self._norm_fn(logits, dim=-1)

    def gates(self) -> torch.Tensor | None:
        if self.gate_logits is None:
            return None
        return torch.sigmoid(self.gate_logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"AbstractFeatureMixer expected last dimension {self.in_features}, "
                f"got {x.shape[-1]}"
            )

        weights = self.mixing_weights().to(dtype=x.dtype, device=x.device)
        abstract = torch.einsum("...f,kf->...k", x, weights)

        gates = self.gates()
        if gates is not None:
            abstract = abstract * gates.to(dtype=x.dtype, device=x.device)

        if self.mode == "replace":
            return abstract
        return torch.cat([x, abstract], dim=-1)

    def _diversity_loss(self, weights: torch.Tensor) -> torch.Tensor:
        if weights.shape[0] <= 1:
            return weights.new_tensor(0.0)

        normalized = F.normalize(weights, p=2, dim=-1, eps=self.eps)
        similarity = normalized @ normalized.t()
        off_diag_mask = ~torch.eye(weights.shape[0], dtype=torch.bool, device=weights.device)
        penalty = torch.clamp(similarity[off_diag_mask] - self.diversity_tau, min=0.0).pow(2)

        gates = self.gates()
        if gates is None:
            return penalty.mean()

        pair_weights = (gates[:, None] * gates[None, :])[off_diag_mask]
        return (penalty * pair_weights).sum() / pair_weights.sum().clamp_min(self.eps)

    def regularization_components(self) -> dict[str, torch.Tensor]:
        weights = self.mixing_weights()
        zero = weights.new_tensor(0.0)

        entropy = -(weights * torch.log(weights.clamp_min(self.eps))).sum(dim=-1).mean()
        diversity = self._diversity_loss(weights)

        gates = self.gates()
        gate_l1 = gates.mean() if gates is not None else zero

        total = (
            self.entropy_reg * entropy
            + self.diversity_reg * diversity
            + self.gate_l1 * gate_l1
        )

        return {
            "abstract_mixer_entropy": entropy,
            "abstract_mixer_diversity": diversity,
            "abstract_mixer_gate_l1": gate_l1,
            "abstract_mixer_total": total,
        }

    def regularization_loss(self) -> torch.Tensor:
        return self.regularization_components()["abstract_mixer_total"]

    def inspect(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
        active_threshold: float = 1e-3,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        weights_t = self.mixing_weights().detach().cpu()
        gates_t = self.gates()
        gates_cpu = gates_t.detach().cpu() if gates_t is not None else None

        if feature_names is None:
            names = [f"feature_{i}" for i in range(self.in_features)]
        else:
            names = list(feature_names)
            if len(names) != self.in_features:
                raise ValueError(
                    f"feature_names must have length {self.in_features}, got {len(names)}"
                )

        if self.n_abstract_features > 1:
            normed = F.normalize(weights_t, p=2, dim=-1, eps=self.eps)
            sim = normed @ normed.t()
            mask = ~torch.eye(self.n_abstract_features, dtype=torch.bool)
            pairwise = sim[mask]
            mean_similarity = float(pairwise.mean().item())
            max_similarity = float(pairwise.max().item())
        else:
            mean_similarity = 0.0
            max_similarity = 0.0

        abstract_rows = []
        active_counts = []
        for abstract_idx, row in enumerate(weights_t):
            order = torch.argsort(row, descending=True).tolist()
            if top_k is not None:
                order = order[: int(top_k)]

            active_count = int((row > active_threshold).sum().item())
            active_counts.append(active_count)

            gate = float(gates_cpu[abstract_idx].item()) if gates_cpu is not None else None
            abstract_rows.append(
                {
                    "abstract_feature_idx": abstract_idx,
                    "gate": gate,
                    "active": bool(gate is None or gate > active_threshold),
                    "active_feature_count": active_count,
                    "top_feature": names[int(order[0])] if order else None,
                    "weights": [
                        {
                            "feature_index": int(feature_idx),
                            "feature_name": names[int(feature_idx)],
                            "weight": float(row[int(feature_idx)].item()),
                            "rank": rank + 1,
                            "active": bool(row[int(feature_idx)].item() > active_threshold),
                        }
                        for rank, feature_idx in enumerate(order)
                    ],
                }
            )

        off_gates = []
        if gates_cpu is not None:
            off_gates = [
                int(i)
                for i, gate in enumerate(gates_cpu.tolist())
                if float(gate) <= active_threshold
            ]

        return {
            "in_features": self.in_features,
            "n_abstract_features": self.n_abstract_features,
            "output_features": self.output_features,
            "mode": self.mode,
            "norm": self.norm,
            "resolved_norm": self.resolved_norm,
            "temperature": self.temperature,
            "use_gates": self.use_gates,
            "active_threshold": float(active_threshold),
            "mean_pairwise_cosine": mean_similarity,
            "max_pairwise_cosine": max_similarity,
            "mean_active_features_per_abstract": (
                float(sum(active_counts) / len(active_counts)) if active_counts else 0.0
            ),
            "off_abstract_features": off_gates,
            "abstract_features": abstract_rows,
        }

    def get_abstract_feature_summary(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        return self.inspect(feature_names=feature_names)
