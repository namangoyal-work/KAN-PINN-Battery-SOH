"""Augmented Lagrangian loss for enforcing the physics constraint."""

import torch
from torch import nn


class AugmentedLagrangianLoss(nn.Module):
    """Per-sample Lagrange multipliers plus a quadratic penalty term.

    ``lambdas`` and ``sigma`` are optimized with a *maximizing* optimizer
    (gradient ascent), turning training into a min-max problem: the model
    minimizes the loss while the multipliers tighten the physics constraint.
    """

    def __init__(self, num_samples: int):
        super().__init__()
        self.lambdas = nn.Parameter(torch.zeros(num_samples, 1))
        self.sigma = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        u_hat: torch.Tensor,
        u_true: torch.Tensor,
        residual: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (total, data, physics) loss terms for one batch."""
        loss_data = torch.mean((u_hat - u_true) ** 2)
        loss_lambda = torch.mean(self.lambdas[indices] * residual)
        loss_penalty = (self.sigma / 2.0) * torch.mean(residual**2)
        loss_physics = loss_lambda + loss_penalty
        return loss_data + loss_physics, loss_data, loss_physics
