import torch

from src.augmented_lagrangian import AugmentedLagrangianLoss


def test_loss_decomposition():
    loss_fn = AugmentedLagrangianLoss(num_samples=10)
    u_hat = torch.tensor([[0.1], [0.2]])
    u_true = torch.tensor([[0.0], [0.0]])
    residual = torch.tensor([[0.4], [0.6]])
    indices = torch.tensor([0, 1])

    total, data, physics = loss_fn(u_hat, u_true, residual, indices)

    # With zero-initialized lambdas and sigma=1: penalty = 0.5 * mean(res^2).
    expected_data = torch.mean(u_hat**2)
    expected_physics = 0.5 * torch.mean(residual**2)
    assert torch.isclose(data, expected_data)
    assert torch.isclose(physics, expected_physics)
    assert torch.isclose(total, expected_data + expected_physics)


def test_multipliers_receive_gradients():
    loss_fn = AugmentedLagrangianLoss(num_samples=5)
    u_hat = torch.zeros(3, 1)
    u_true = torch.zeros(3, 1)
    residual = torch.ones(3, 1)
    indices = torch.tensor([0, 2, 4])

    total, _, _ = loss_fn(u_hat, u_true, residual, indices)
    total.backward()

    grad = loss_fn.lambdas.grad
    assert grad is not None
    assert torch.all(grad[indices] != 0)
    assert torch.all(grad[[1, 3]] == 0)
