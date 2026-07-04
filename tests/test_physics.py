import torch

from src.physics import VerhulstPhysics


def test_residual_is_zero_for_analytic_verhulst_solution():
    physics = VerhulstPhysics()
    k = physics.k.detach()
    m_delta = (physics.M - physics.ui).detach()
    ui = physics.ui.detach()

    t = torch.linspace(0.0, 500.0, 64).unsqueeze(1).requires_grad_(True)
    # Closed-form logistic solution: u(t) = ui + (M - ui) / (1 + exp(-k t))
    u_hat = ui + m_delta / (1.0 + torch.exp(-k * t))

    residual = physics(t, u_hat)

    assert residual.shape == u_hat.shape
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-6)


def test_detached_graph_falls_back_to_finite_differences():
    physics = VerhulstPhysics()
    model = torch.nn.Linear(3, 1)
    x_in = torch.randn(8, 3)
    t = torch.randn(8, 1).requires_grad_(True)
    u_hat = model(x_in)  # does not depend on t

    residual = physics(t, u_hat, x_in=x_in, model=model)

    # Finite-difference du/dt equals the model weight for the last feature.
    du_dt = model.weight[0, -1].detach()
    ud = u_hat.detach() - physics.ui.detach()
    md = physics.M.detach() - physics.ui.detach()
    expected = du_dt - physics.k.detach() * ud * (1.0 - ud / md)
    assert torch.allclose(residual.detach(), expected, atol=1e-3)
