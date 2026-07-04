"""Verhulst (logistic) degradation residual used as the physics constraint."""

import torch
from torch import nn


class VerhulstPhysics(nn.Module):
    """Residual of the Verhulst degradation ODE with learnable parameters.

    The capacity loss ``u(t)`` is constrained to follow

        du/dt = k * (u - u_i) * (1 - (u - u_i) / (M - u_i))

    where ``k`` (growth rate), ``M`` (saturation capacity loss) and ``u_i``
    (initial loss offset) are learned jointly with the network. The forward
    pass returns the pointwise residual ``du/dt - G(u)``.
    """

    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(torch.tensor([0.003], dtype=torch.float32))
        self.M = nn.Parameter(torch.tensor([0.95], dtype=torch.float32))
        self.ui = nn.Parameter(torch.tensor([0.016], dtype=torch.float32))

    def forward(
        self,
        t: torch.Tensor,
        u_hat: torch.Tensor,
        x_in: torch.Tensor | None = None,
        model: nn.Module | None = None,
    ) -> torch.Tensor:
        du_dt = torch.autograd.grad(
            outputs=u_hat,
            inputs=t,
            grad_outputs=torch.ones_like(u_hat),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if du_dt is None:
            # u_hat does not depend on t through the autograd graph; fall back
            # to a central finite difference on the last input feature.
            if x_in is None or model is None:
                return torch.zeros_like(u_hat)
            delta = 1e-4
            x_plus = x_in.clone()
            x_plus[:, -1] += delta
            x_minus = x_in.clone()
            x_minus[:, -1] -= delta
            du_dt = (model(x_plus) - model(x_minus)) / (2.0 * delta)

        ud = u_hat - self.ui
        md = self.M - self.ui
        growth = self.k * ud * (1.0 - (ud / md))
        return du_dt - growth
