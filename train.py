"""Training loop for the augmented-Lagrangian physics-informed KAN (AL-PKAN)."""

import torch
from torch import optim
from torch.utils.data import DataLoader

from src.augmented_lagrangian import AugmentedLagrangianLoss
from src.kan_pinn import KANPINN
from src.physics import VerhulstPhysics


def train_al_pkan(
    dataloader: DataLoader,
    epochs: int = 200,
    lr_model: float = 1e-3,
    lr_al: float = 1e-3,
) -> tuple[KANPINN, VerhulstPhysics]:
    """Jointly train the KAN, the ODE parameters and the Lagrange multipliers.

    The model and physics parameters are minimized while the multipliers are
    maximized (``maximize=True``), following the augmented Lagrangian method.
    """
    model = KANPINN(input_dim=2050, hidden_dim=64, grid_size=2, spline_order=3)
    physics = VerhulstPhysics()

    # Lambdas are indexed by position in the *full* dataset, so unwrap Subsets.
    dataset = dataloader.dataset
    num_samples = len(dataset.dataset) if hasattr(dataset, "dataset") else len(dataset)
    al_loss_fn = AugmentedLagrangianLoss(num_samples=num_samples)

    optimizer_model = optim.AdamW(
        list(model.parameters()) + list(physics.parameters()), lr=lr_model
    )
    optimizer_al = optim.AdamW(al_loss_fn.parameters(), lr=lr_al, maximize=True)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for x_features, t, u_true, indices in dataloader:
            t.requires_grad_(True)
            # Route t through the input so du/dt is available via autograd
            # (the last feature column is the normalized cycle index).
            x_tracked = torch.cat([x_features[:, :-1], t], dim=1)

            optimizer_model.zero_grad()
            optimizer_al.zero_grad()

            u_hat = model(x_tracked)
            residual = physics(t, u_hat, x_tracked, model)
            total_loss, _, _ = al_loss_fn(u_hat, u_true, residual, indices)

            total_loss.backward()
            optimizer_model.step()
            optimizer_al.step()
            epoch_loss += total_loss.item()

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {epoch_loss / len(dataloader):.6f} | "
                f"Sigma: {al_loss_fn.sigma.item():.4f}"
            )
    return model, physics
