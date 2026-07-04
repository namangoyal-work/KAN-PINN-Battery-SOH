"""Kolmogorov-Arnold Network backbone for SOH estimation."""

import torch
from kan import KAN
from torch import nn


class KANPINN(nn.Module):
    """KAN that maps a per-cycle feature vector to capacity loss ``u = 1 - SOH``.

    The last feature dimension is the normalized cycle index ``t``, which the
    physics residual differentiates against.
    """

    def __init__(
        self,
        input_dim: int = 2050,
        hidden_dim: int = 64,
        grid_size: int = 2,
        spline_order: int = 3,
    ):
        super().__init__()
        self.kan = KAN(
            width=[input_dim, hidden_dim, hidden_dim, 1],
            grid=grid_size,
            k=spline_order,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan(x.to(torch.float32))
