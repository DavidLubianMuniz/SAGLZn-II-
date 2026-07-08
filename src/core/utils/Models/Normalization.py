import torch
import torch.nn as nn

from core.enums.Normalization import Normalization, resolve_normalization


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6, dims: int = 1):
        super().__init__()
        self.eps = eps
        self.dims = dims

        if dims == 2:
            self.weight = nn.Parameter(torch.ones(1, normalized_shape, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, normalized_shape, 1, 1))
        else:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dims == 2:
            rms = torch.sqrt(torch.mean(x.pow(2), dim=1, keepdim=True) + self.eps)
        else:
            rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight + self.bias


class DynamicTanhNorm(nn.Module):
    def __init__(self, normalized_shape: int, init_alpha: float = 0.5, dims: int = 1):
        super().__init__()
        self.dims = dims
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        if dims == 2:
            self.weight = nn.Parameter(torch.ones(1, normalized_shape, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, normalized_shape, 1, 1))
        else:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.tanh(self.alpha * x) + self.bias


class DynamicErfNorm(nn.Module):
    def __init__(self, normalized_shape: int, init_alpha: float = 0.5, dims: int = 1):
        super().__init__()
        self.dims = dims
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        if dims == 2:
            self.weight = nn.Parameter(torch.ones(1, normalized_shape, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, normalized_shape, 1, 1))
        else:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.erf(self.alpha * x) + self.bias


def build_normalization(normalization, normalized_shape: int, eps: float = 1e-6, dims: int = 1) -> nn.Module:
    norm = resolve_normalization(normalization)

    if norm == Normalization.NONE:
        return nn.Identity()

    if norm == Normalization.BATCH:
        return nn.BatchNorm2d(normalized_shape, eps=eps) if dims == 2 else nn.BatchNorm1d(normalized_shape, eps=eps)

    if norm == Normalization.LAYER:
        return nn.GroupNorm(1, normalized_shape, eps=eps) if dims == 2 else nn.LayerNorm(normalized_shape, eps=eps)

    if norm == Normalization.RMS:
        return RMSNorm(normalized_shape, eps=eps, dims=dims)

    if norm == Normalization.DYT:
        return DynamicTanhNorm(normalized_shape, dims=dims)

    if norm == Normalization.DERF:
        return DynamicErfNorm(normalized_shape, dims=dims)

    raise ValueError(f"Unsupported normalization: {normalization}")
