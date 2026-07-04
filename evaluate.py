"""Evaluate a trained AL-PKAN checkpoint on a held-out test set."""

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.kan_pinn import KANPINN
from src.metrics import calculate_metrics


def evaluate_model(
    test_dataloader: DataLoader,
    model_path: str = "kan_pinn_model.pth",
    plot_path: str = "evaluation_plot.png",
) -> dict[str, float]:
    """Print RMSPE/MAE/R^2 on the test set and save a parity plot."""
    model = KANPINN(input_dim=2050, hidden_dim=64, grid_size=2, spline_order=3)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    predictions, ground_truths = [], []
    with torch.no_grad():
        for x_features, _, u_true, _ in test_dataloader:
            u_hat = model(x_features)
            predictions.extend(u_hat.squeeze(1).tolist())
            ground_truths.extend(u_true.squeeze(1).tolist())

    metrics = calculate_metrics(torch.tensor(predictions), torch.tensor(ground_truths))

    print("--- Test Set Results ---")
    print(f"RMSPE: {metrics['RMSPE']:.3f}%")
    print(f"MAE:   {metrics['MAE']:.3f}%")
    print(f"R^2:   {metrics['R2']:.3f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(ground_truths, predictions, alpha=0.5, color="blue", label="Predictions")
    min_val = min(min(ground_truths), min(predictions))
    max_val = max(max(ground_truths), max(predictions))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Fit")
    plt.xlabel("True Capacity Loss (1 - SOH)")
    plt.ylabel("Predicted Capacity Loss")
    plt.title("AL-PKAN Model Evaluation")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

    return metrics
