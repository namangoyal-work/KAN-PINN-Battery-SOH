import torch

from src.metrics import calculate_metrics


def test_perfect_prediction():
    u = torch.tensor([0.1, 0.2, 0.3, 0.4])
    metrics = calculate_metrics(u, u)

    assert metrics["MAE"] == 0.0
    assert metrics["RMSPE"] == 0.0
    assert abs(metrics["R2"] - 1.0) < 1e-6


def test_mae_is_reported_in_percent():
    u_true = torch.tensor([0.1, 0.2])
    u_pred = torch.tensor([0.15, 0.25])
    metrics = calculate_metrics(u_pred, u_true)

    assert abs(metrics["MAE"] - 5.0) < 1e-4
    assert metrics["R2"] < 1.0
