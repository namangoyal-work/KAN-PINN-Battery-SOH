import torch

from src.kan_pinn import KANPINN


def test_forward_shape_and_dtype(tmp_path, monkeypatch):
    # pykan writes checkpoints to ./model on instantiation; keep that out of the repo.
    monkeypatch.chdir(tmp_path)
    model = KANPINN(input_dim=8, hidden_dim=4, grid_size=2, spline_order=3)

    x = torch.randn(5, 8, dtype=torch.float64)  # non-float32 input is converted
    out = model(x)

    assert out.shape == (5, 1)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
